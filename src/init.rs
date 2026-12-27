//! `sonde-llm init`: a starter launcher and target profile for a new model, wired with the Day-0 serving settings that
//! always win, so its first boot starts from a configuration `preflight --strict` accepts. The starter is a plain
//! launcher (one detached `docker run`, the image pinned by digest, its cache keyed by that digest): host glue such as
//! GPU locks, gateways and private paths wraps it rather than editing it. Templates live in `assets/init/` and are
//! filled by plain substitution.

use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::LazyLock;

use regex::Regex;
use serde_json::{Map, Value, json};

use crate::schema::{TargetProfile, config_err};

const VLLM_TEMPLATE: &str = include_str!("../assets/init/vllm.sh");
const TABBY_TEMPLATE: &str = include_str!("../assets/init/tabbyapi.sh");

/// Written when no digest is given: no registry serves it, so an unpinned starter cannot boot by accident.
const PLACEHOLDER_HEX: &str = "0000000000000000000000000000000000000000000000000000000000000000";

/// Above `preflight`'s `min_images` default (32): agents resend every screenshot in the history.
const IMAGE_CAP: u32 = 64;

/// The `measure` shapes and bench levels, each capped at the engine's slots so no level only measures queueing.
const LEVELS: [u32; 3] = [1, 4, 8];
/// The deep shape written when the engine has this many slots: as many agents, each on a long code prompt.
const DEEP_STREAMS: u32 = 16;
const DEEP_CONTEXT: u64 = 32_000;
/// At 1,024 a fast engine's first stream can finish before the last of 16 has prefilled its 32K prompt, leaving too
/// short a steady window (or none).
const DEEP_ANSWER: u64 = 2_048;
/// The client window the deep shape needs: its context, its answer, and room for the task and the template.
const DEEP_WINDOW: u64 = 36_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Engine {
    Vllm,
    Tabby,
}

impl FromStr for Engine {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "vllm" => Ok(Engine::Vllm),
            "tabby" => Ok(Engine::Tabby),
            other => Err(format!("engine {other:?} is neither vllm nor tabby")),
        }
    }
}

impl Engine {
    /// The engine's official public image.
    pub fn default_image(self) -> &'static str {
        match self {
            Engine::Vllm => "vllm/vllm-openai",
            Engine::Tabby => "ghcr.io/theroyallab/tabbyapi",
        }
    }
}

/// Options for `sonde-llm init --profile-only`: writes a standalone, annotated `sonde-llm.yaml` for bare-metal or
/// custom `/v1` servers (llama.cpp, MLX, SGLang, vLLM, TabbyAPI, or custom CUDA/ROCm/Metal engines) with no Docker
/// launcher required.
#[derive(Debug, Clone)]
pub struct ProfileOnlyOptions {
    pub model: Option<String>,
    pub port: u16,
    pub max_model_len: u64,
    pub max_num_seqs: u32,
    pub reasoning_parser: Option<String>,
    pub tool_parser: Option<String>,
    pub vision: bool,
    pub out: PathBuf,
    pub force: bool,
}

/// Render and validate an annotated `sonde-llm.yaml` target profile for bare-metal or custom `/v1` servers.
pub fn profile_yaml(o: &ProfileOnlyOptions) -> anyhow::Result<String> {
    if let Some(m) = o.model.as_deref() {
        checked("--model", m, &SERVED, "letters, digits and . _ : / -")?;
    }
    for (flag, parser) in [("--reasoning-parser", &o.reasoning_parser), ("--tool-parser", &o.tool_parser)] {
        if let Some(p) = parser {
            checked(flag, p, &NAME, "a parser name (letters, digits, . _ -)")?;
        }
    }
    if o.port == 0 {
        return Err(config_err("--port must be a TCP port"));
    }
    if o.max_num_seqs == 0 || o.max_num_seqs > 64 {
        return Err(config_err("--max-num-seqs must be between 1 and 64"));
    }
    let margin = TargetProfile::default().context_margin;
    if o.max_model_len <= margin {
        return Err(config_err(format!(
            "--max-model-len must exceed the profile's context margin ({margin}): the client window is the difference"
        )));
    }
    let window = o.max_model_len - margin;
    let mut levels: Vec<u32> = [1, 4, 8].into_iter().filter(|&c| c <= o.max_num_seqs).collect();
    if levels.is_empty() {
        levels.push(1);
    }
    let levels_yaml = levels.iter().map(u32::to_string).collect::<Vec<_>>().join(", ");

    let mut out = String::new();
    out.push_str("# sonde-llm target profile (auto-discovered from ./sonde-llm.yaml or $SONDE_PROFILE).\n");
    out.push_str("# Pass --no-profile to ignore this file and run in zero-config discovery mode.\n");
    out.push_str("# Unknown keys are rejected so typos never silently disable a check. See docs/profiles.md.\n\n");
    match o.model.as_deref() {
        Some(m) => out.push_str(&format!("model: {m}\n")),
        None => out.push_str("# model: my-model-id   # omit to auto-discover from /v1/models\n"),
    }
    out.push_str(&format!("server_port: {}\n", o.port));
    out.push_str(&format!("context_window: {window}\n"));
    out.push_str(&format!("context_margin: {margin}\n"));
    out.push_str(&format!("concurrency: {}\n", o.max_num_seqs));
    if o.vision {
        out.push_str("vision: true\n");
        out.push_str("min_images: 12\n");
    } else {
        out.push_str("# vision: true\n# min_images: 12\n");
    }
    if let Some(p) = o.reasoning_parser.as_deref() {
        out.push_str(&format!("reasoning_parser: {p}\nreasoning_history: after_last_user\n"));
    } else {
        out.push_str("# reasoning_parser: deepseek_r1\n# reasoning_history: after_last_user\n");
    }
    if let Some(p) = o.tool_parser.as_deref() {
        out.push_str(&format!("tool_parser: {p}\n"));
    } else {
        out.push_str("# tool_parser: hermes\n");
    }
    out.push_str(
        "\n# Uncomment to enforce strict prefix-cache identity (N19) or reasoning effort levels (N05):\n\
         # cache_identity_gate: true\n\
         # cache_max_drift: 0.05\n\
         # efforts: [low, medium, high]\n\n",
    );
    out.push_str(&format!(
        "cliff:\n  \
           long_tokens: {}\n  \
           decode_tokens: 256\n  \
           prefill_tokens: {}\n  \
           deep_warm_ttft_ratio: 0.25\n  \
           prefill_contention_min: 0.50\n  \
           # stall_s: 1.0\n  \
           # itl_p99_max_ms: 250.0\n  \
           # request:\n  \
           #   ignore_eos: true\n\n",
        (window / 2).clamp(4096, 131_072),
        (window / 8).clamp(2048, 16_384),
    ));
    out.push_str(&format!(
        "bench:\n  \
           concurrency: [{levels_yaml}]\n  \
           # prefill_ramp: [4096, 16384, 32768]\n  \
           # determinism_advisory: \"kernels not batch-invariant\"\n  \
           # dataset: ./prompts.jsonl\n\n"
    ));
    out.push_str(
        "telemetry:\n  \
           nvidia_smi: false\n  \
           # nvidia_smi: true\n  \
           # metrics_url: http://127.0.0.1:8000/metrics\n  \
           # min_free_mib: 1024\n",
    );

    // Guarantee the generated YAML parses cleanly under deny_unknown_fields and passes validation.
    let parsed: TargetProfile =
        serde_yaml_ng::from_str(&out).map_err(|e| anyhow::anyhow!("generated profile failed to parse: {e}"))?;
    parsed.validate()?;
    Ok(out)
}

/// Write an annotated standalone `sonde-llm.yaml` to `o.out` (or `<o.out>/sonde-llm.yaml` when `o.out` is an
/// existing directory), refusing to overwrite without `o.force`.
pub fn write_profile_only(o: &ProfileOnlyOptions) -> anyhow::Result<PathBuf> {
    let yaml = profile_yaml(o)?;
    let path = if o.out.is_dir() { o.out.join("sonde-llm.yaml") } else { o.out.clone() };
    if !o.force && path.exists() {
        return Err(config_err(format!("{} already exists (pass --force to overwrite)", path.display())));
    }
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&path, yaml)?;
    Ok(path)
}

/// What `sonde-llm init` was asked for.
#[derive(Debug, Clone)]
pub struct Options {
    pub engine: Engine,
    /// An absolute checkpoint directory (mounted read-only) or, for vLLM, a hub id.
    pub model: String,
    pub served_name: String,
    pub out: PathBuf,
    pub tp: u32,
    /// `pcie` or `nvlink`; required from two GPUs.
    pub interconnect: Option<String>,
    pub port: u16,
    pub max_model_len: u64,
    pub max_num_seqs: u32,
    /// Repository without a digest; default the engine's public image.
    pub image: Option<String>,
    /// `sha256:<64 hex>`; default a placeholder that cannot be pulled.
    pub image_digest: Option<String>,
    pub reasoning_parser: Option<String>,
    pub tool_parser: Option<String>,
    pub vision: bool,
    pub force: bool,
}

/// The two files and what the operator still has to do before the first boot.
#[derive(Debug, Clone)]
pub struct Starter {
    pub serve_sh: String,
    pub profile: Value,
    pub notes: Vec<String>,
}

static NAME: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[A-Za-z0-9][A-Za-z0-9._-]*$").expect("valid regex"));
static SERVED: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[A-Za-z0-9][A-Za-z0-9._:/-]*$").expect("valid regex"));
static IMAGE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[a-z0-9][a-z0-9._/:-]*$").expect("valid regex"));
static DIGEST: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^sha256:([0-9a-f]{64})$").expect("valid regex"));
static PATH: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^/[A-Za-z0-9._/+@-]*$").expect("valid regex"));
static HUB_ID: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[A-Za-z0-9][A-Za-z0-9._-]*(/[A-Za-z0-9._-]+)?$").expect("valid regex"));

/// Values go into the script and the YAML unquoted, so each is held to characters neither interprets.
fn checked<'s>(what: &str, value: &'s str, re: &Regex, shape: &str) -> anyhow::Result<&'s str> {
    if re.is_match(value) { Ok(value) } else { Err(config_err(format!("{what} {value:?} must be {shape}"))) }
}

/// The starter for `o`, validated: the profile is loaded and checked as `preflight` would load it.
pub fn starter(o: &Options) -> anyhow::Result<Starter> {
    let tabby = o.engine == Engine::Tabby;
    let served = if tabby {
        // TabbyAPI names the model after its directory, which the starter mounts under this name.
        checked("--served-name", &o.served_name, &NAME, "a directory name (letters, digits, . _ -) for TabbyAPI")?
    } else {
        checked("--served-name", &o.served_name, &SERVED, "letters, digits and . _ : / -")?
    };
    for (flag, parser) in [("--reasoning-parser", &o.reasoning_parser), ("--tool-parser", &o.tool_parser)] {
        if let Some(p) = parser {
            checked(flag, p, &NAME, "a parser name (letters, digits, . _ -)")?;
        }
    }
    let image =
        checked("--image", o.image.as_deref().unwrap_or(o.engine.default_image()), &IMAGE, "a lowercase repository")?;
    let digest = match &o.image_digest {
        Some(d) => {
            checked("--image-digest", d, &DIGEST, "sha256: and 64 lowercase hex digits")?.trim_start_matches("sha256:")
        }
        None => PLACEHOLDER_HEX,
    };
    let local = o.model.starts_with('/');
    if local {
        checked("--model", &o.model, &PATH, "an absolute path of letters, digits and . _ / + @ -")?;
    } else if tabby {
        return Err(config_err("TabbyAPI loads a local checkpoint: pass --model as an absolute directory"));
    } else {
        checked("--model", &o.model, &HUB_ID, "an absolute path (the starter may run on another host) or a hub id")?;
    }
    let interconnect = o.interconnect.as_deref();
    if let Some(i) = interconnect.filter(|i| !matches!(*i, "pcie" | "nvlink")) {
        return Err(config_err(format!("--interconnect {i:?} is neither pcie nor nvlink")));
    }
    if o.tp == 0 {
        return Err(config_err("--tp must be at least 1"));
    }
    if o.tp >= 2 && interconnect.is_none() {
        return Err(config_err("--tp 2 or more needs --interconnect pcie|nvlink: it decides the all-reduce"));
    }
    if o.port == 0 {
        return Err(config_err("--port must be a TCP port"));
    }
    if o.max_num_seqs < 2 {
        return Err(config_err("--max-num-seqs must be at least 2: sonde-llm qualifies concurrent agents"));
    }
    let margin = TargetProfile::default().context_margin;
    if o.max_model_len <= margin {
        return Err(config_err(format!(
            "--max-model-len must exceed the profile's context margin ({margin}): the client window is the difference"
        )));
    }

    let name = served.replace([':', '/'], "-");
    let mut vars: Vec<(&str, String)> = vec![
        ("name", name),
        ("port", o.port.to_string()),
        ("digest", digest.to_string()),
        ("image", image.to_string()),
        ("tp", o.tp.to_string()),
        ("served_name", served.to_string()),
        ("max_model_len", o.max_model_len.to_string()),
        ("max_num_seqs", o.max_num_seqs.to_string()),
        (
            "digest_note",
            if o.image_digest.is_none() { " PLACEHOLDER: set the image's digest.".into() } else { String::new() },
        ),
    ];
    let mut notes = Vec::new();
    if o.image_digest.is_none() {
        notes.push(format!(
            "IMAGE_SHA256 in serve.sh is a placeholder of 64 zeros, which no registry serves: pin the image before the first boot (the Digest that `docker buildx imagetools inspect {image}:<tag>` prints, without its sha256: prefix), or re-run init with --image-digest."
        ));
    }
    let template = if tabby {
        vars.extend(tabby_vars(o));
        TABBY_TEMPLATE
    } else {
        vars.extend(vllm_vars(o, local, &mut notes));
        VLLM_TEMPLATE
    };
    // TabbyAPI's config always turns reasoning on (`reasoning: true`), so its profile always declares the history.
    if o.reasoning_parser.is_some() || tabby {
        notes.push("profile reasoning_history is after_last_user, a starting declaration: the reasoning-history row of check (N13) shows which turns the template keeps; declare that.".into());
    }
    let profile = profile(o, served, margin);
    let mut loaded: TargetProfile = serde_json::from_value(profile.clone())
        .map_err(|e| config_err(format!("the starter profile does not load: {e}")))?;
    loaded.source = "profile.json".into();
    loaded.validate()?;
    Ok(Starter { serve_sh: render(template, &vars), profile, notes })
}

/// TabbyAPI's config lines that depend on the options.
fn tabby_vars(o: &Options) -> Vec<(&'static str, String)> {
    let tensor_parallel = match o.interconnect.as_deref().filter(|_| o.tp >= 2) {
        Some(i) => {
            let backend = if i == "nvlink" { "nccl" } else { "native" };
            format!(
                "# Tensor parallelism over the {} GPUs; TabbyAPI advises native on PCIe and nccl on NVLink.\ntensor_parallel: true\ntensor_parallel_backend: {backend}",
                o.tp
            )
        }
        None => String::new(),
    };
    let modality = if o.vision {
        "# Agents send screenshots: the vision tower is loaded.\nvision: true"
    } else {
        "# Text only (init --vision serves images).\nvision: false"
    };
    let (tool_format, tool_why) = match &o.tool_parser {
        Some(t) => (t.clone(), " in the chat template's format"),
        None => ("auto".into(), "; auto takes the format from the chat template"),
    };
    vec![
        ("model_dir", o.model.clone()),
        ("tensor_parallel", tensor_parallel),
        ("modality", modality.into()),
        ("tool_format", tool_format),
        ("tool_why", tool_why.into()),
    ]
}

/// vLLM's model source and the arguments that depend on the options; a missing parser is noted, since preflight
/// FAILs the launcher without it.
fn vllm_vars(o: &Options, local: bool, notes: &mut Vec<String>) -> Vec<(&'static str, String)> {
    let (model_vars, model_mount, model_arg, more_dirs) = if local {
        (
            format!("# The checkpoint, mounted read-only.\nMODEL_DIR={}", o.model),
            "-v \"$MODEL_DIR:/model:ro\"",
            "/model",
            "",
        )
    } else {
        (
            format!(
                "# Downloaded at the first boot into a cache every image shares: weights do not depend on the image.\nMODEL={}\nHF_DIR=$CACHE_ROOT/huggingface",
                o.model
            ),
            "-v \"$HF_DIR:/root/.cache/huggingface\"",
            "\"$MODEL\"",
            " \"$HF_DIR\"",
        )
    };
    let modality = if o.vision {
        format!(
            "# Agents resend every screenshot in the history: the cap must exceed the profile's min_images.\n--limit-mm-per-prompt '{{\"image\":{IMAGE_CAP}}}'"
        )
    } else {
        "# Text only: the vision encoder, if any, is not loaded and its memory goes to the KV cache.\n--language-model-only".into()
    };
    let mut parsers = Vec::new();
    match &o.reasoning_parser {
        Some(r) => parsers.push(format!(
            "# Reasoning is returned in reasoning_content, apart from the answer.\n--reasoning-parser {r}"
        )),
        None => notes.push("no --reasoning-parser: preflight's reasoning-parser row FAILs until serve.sh passes the chat template's --reasoning-parser.".into()),
    }
    match &o.tool_parser {
        Some(t) => parsers.push(format!(
            "# Tool calls come back structured, and the model decides when to call one.\n--enable-auto-tool-choice\n--tool-call-parser {t}"
        )),
        None => notes.push("no --tool-parser: preflight's tool-call-parser and auto-tools rows FAIL until serve.sh passes the chat template's --tool-call-parser with --enable-auto-tool-choice.".into()),
    }
    vec![
        ("model_vars", model_vars),
        ("model_mount", model_mount.into()),
        ("model_arg", model_arg.into()),
        ("more_dirs", more_dirs.into()),
        ("modality", modality),
        ("parsers", parsers.join("\n")),
    ]
}

/// The target profile: what the starter serves, and bench sizes for a qualify of about six minutes.
fn profile(o: &Options, served: &str, margin: u64) -> Value {
    let mut p = Map::new();
    p.insert(
        "notes".into(),
        json!(
            "Written by sonde-llm init. context_window is the server length minus context_margin: set the client's real window. concurrency is the engine's slots (at most 64). bench sizes keep bench --mode qualify near 6 minutes; bench.shapes are greedy decode shapes for measure, read as a regression guard; with 16 slots or more and a client window of 36,000 tokens or more, code@c16-32k runs 16 streams on 32K code prompts answering 2,048 tokens, because at 1,024 a fast engine's first stream can end before the last one has prefilled; it needs about 545K tokens of KV pool resident at once (measure --class numerics prefills every pass's set first, about 2.2M), so on a smaller pool drop it or lower its context_tokens."
        ),
    );
    p.insert("model".into(), json!(served));
    p.insert("vision".into(), json!(o.vision));
    if !o.vision {
        p.insert("text_only_reason".into(), json!("sonde-llm init without --vision: a text-only recipe"));
    }
    p.insert("context_window".into(), json!(o.max_model_len - margin));
    p.insert("context_margin".into(), json!(margin));
    p.insert("concurrency".into(), json!(o.max_num_seqs.min(64)));
    p.insert("server_port".into(), json!(o.port));
    if let Some(t) = &o.tool_parser {
        p.insert("tool_parser".into(), json!(t));
    }
    if let Some(r) = &o.reasoning_parser {
        p.insert("reasoning_parser".into(), json!(r));
    }
    if o.reasoning_parser.is_some() || o.engine == Engine::Tabby {
        p.insert("reasoning_history".into(), json!("after_last_user"));
    }
    if let Some(i) = &o.interconnect {
        p.insert("interconnect".into(), json!(i));
    }
    if o.engine == Engine::Tabby {
        // The official image runs main.py, TabbyAPI's own entry point, which reads the mounted config.
        p.insert("launcher_commands".into(), json!({"main.py": "tabbyapi"}));
    }
    p.insert("telemetry".into(), json!({"nvidia_smi": true}));
    let mut levels: Vec<u32> = LEVELS.iter().map(|&c| c.min(o.max_num_seqs)).collect();
    levels.dedup();
    let mut shapes: Vec<Value> = levels
        .iter()
        .map(|c| {
            json!({"id": format!("decode@c{c}"), "concurrency": c, "context_tokens": 2000, "content": "prose",
                   "passes": 4, "request": {"temperature": 0}})
        })
        .collect();
    if o.max_num_seqs >= DEEP_STREAMS && o.max_model_len - margin >= DEEP_WINDOW {
        shapes.push(json!({"id": format!("code@c{DEEP_STREAMS}-32k"), "concurrency": DEEP_STREAMS,
                           "context_tokens": DEEP_CONTEXT, "content": "code", "answer_tokens": DEEP_ANSWER,
                           "passes": 4, "request": {"temperature": 0}}));
    }
    let mut bench = json!({
        "floor_requests_c1": 12,
        "floor_requests": 40,
        "code_gen_tokens": 2048,
        "ceiling_rounds": 1,
        "concurrency": levels,
        // Both engines honour min_tokens, which fixes each answer's length where ignore_eos may be ignored.
        "length_field": "min_tokens",
    });
    if o.engine == Engine::Vllm {
        // Usage on every frame makes measure's decode and tokens per step exact over the steady window.
        bench["continuous_usage"] = json!(true);
    }
    bench["shapes"] = json!(shapes);
    bench["verdict"] = json!({"guard": true});
    p.insert("bench".into(), bench);
    Value::Object(p)
}

/// `{{key}}` → its value. A line that is only a placeholder becomes the value's lines at its indentation, or nothing
/// when the value is empty.
fn render(template: &str, vars: &[(&str, String)]) -> String {
    let mut out = String::new();
    for line in template.lines() {
        let whole = line.trim().strip_prefix("{{").and_then(|k| k.strip_suffix("}}"));
        if let Some((_, v)) = whole.and_then(|k| vars.iter().find(|(name, _)| *name == k)) {
            let indent = &line[..line.len() - line.trim_start().len()];
            for l in v.lines() {
                out.push_str(&format!("{indent}{l}\n"));
            }
            continue;
        }
        let mut l = line.to_string();
        for (k, v) in vars {
            l = l.replace(&format!("{{{{{k}}}}}"), v);
        }
        out.push_str(&l);
        out.push('\n');
    }
    out
}

/// Write `<out>/serve.sh` (executable) and `<out>/profile.json`; existing files are kept unless `force`.
pub fn write(o: &Options) -> anyhow::Result<Starter> {
    let s = starter(o)?;
    let (sh, pj) = (o.out.join("serve.sh"), o.out.join("profile.json"));
    if !o.force
        && let Some(p) = [&sh, &pj].into_iter().find(|p| std::fs::symlink_metadata(p).is_ok())
    {
        return Err(config_err(format!("{} exists: pass --force to overwrite it", p.display())));
    }
    std::fs::create_dir_all(&o.out)?;
    std::fs::write(&sh, &s.serve_sh)?;
    executable(&sh)?;
    std::fs::write(&pj, serde_json::to_string_pretty(&s.profile)? + "\n")?;
    Ok(s)
}

#[cfg(unix)]
fn executable(path: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755))
}

#[cfg(not(unix))]
fn executable(_: &Path) -> std::io::Result<()> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options(engine: Engine) -> Options {
        Options {
            engine,
            model: "/models/example".into(),
            served_name: "example-model".into(),
            out: PathBuf::from("out"),
            tp: 1,
            interconnect: None,
            port: 8000,
            max_model_len: 131_072,
            max_num_seqs: 8,
            image: None,
            image_digest: None,
            reasoning_parser: None,
            tool_parser: None,
            vision: false,
            force: false,
        }
    }

    #[test]
    fn every_placeholder_is_filled() {
        for engine in [Engine::Vllm, Engine::Tabby] {
            for (tp, vision) in [(1, false), (2, true)] {
                let o = Options { tp, vision, interconnect: Some("pcie".into()), ..options(engine) };
                let s = starter(&o).unwrap();
                assert!(!s.serve_sh.contains("{{") && !s.serve_sh.contains("}}"), "{}", s.serve_sh);
            }
        }
    }

    #[test]
    fn levels_never_exceed_the_slots() {
        let s = starter(&Options { max_num_seqs: 2, ..options(Engine::Vllm) }).unwrap();
        assert_eq!(s.profile["bench"]["concurrency"], json!([1, 2]));
        let ids: Vec<&str> =
            s.profile["bench"]["shapes"].as_array().unwrap().iter().map(|x| x["id"].as_str().unwrap()).collect();
        assert_eq!(ids, ["decode@c1", "decode@c2"]);
        assert_eq!(s.profile["concurrency"], 2);
    }

    #[test]
    fn sixteen_slots_add_a_deep_shape_that_answers_long_enough() {
        let shape = |o: &Options| {
            let s = starter(o).unwrap();
            s.profile["bench"]["shapes"].as_array().unwrap().iter().find(|x| x["concurrency"] == 16).cloned()
        };
        let deep = shape(&Options { max_num_seqs: 16, ..options(Engine::Vllm) }).expect("a c16 shape");
        assert_eq!(
            (&deep["id"], &deep["context_tokens"], &deep["answer_tokens"], &deep["content"]),
            (&json!("code@c16-32k"), &json!(32_000), &json!(2_048), &json!("code"))
        );
        // More slots still write it at 16 streams; fewer slots, or a window that cannot hold it, write none.
        assert!(shape(&Options { max_num_seqs: 64, ..options(Engine::Tabby) }).is_some());
        assert!(shape(&Options { max_num_seqs: 15, ..options(Engine::Vllm) }).is_none());
        assert!(shape(&Options { max_num_seqs: 16, max_model_len: 32_768, ..options(Engine::Vllm) }).is_none());
        let s = starter(&Options { max_num_seqs: 16, ..options(Engine::Vllm) }).unwrap();
        assert_eq!(s.profile["bench"]["concurrency"], json!([1, 4, 8]), "bench levels unchanged");
    }
}
