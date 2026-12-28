//! Day-0 rows (N17): the serving settings that always win on a new model's first boot, read from the launcher before
//! Boot #1. A profile states a deliberate deviation in `day0_accept`: the row then PASSes with the reason echoed, and an
//! acceptance the launcher no longer needs says so.

use serde_json::Value;

use super::Branch;
use super::launcher::{Arg, Container, is_unresolved};
use crate::schema::{Findings, Status, TargetProfile};

/// Every Day-0 row id: the keys `day0_accept` may name.
pub const DAY0_ROWS: &[&str] = &[
    "day0-kv-dtype",
    "day0-async-scheduling",
    "day0-chunked-prefill",
    "day0-allreduce",
    "day0-cuda-graphs",
    "day0-compile-cache",
    "day0-triton-cache",
    "day0-reasoning-history",
    "day0-tensor-parallel",
];

const NEED: &str = "N17";

/// vLLM KV cache dtypes of 8 bits or fewer: the fp8 family, int8/int4 per token head, NVFP4/MXFP4 and the sub-8-bit
/// TurboQuant, Octave and UltraQuant families. `auto`, `bfloat16`, `float16` and `half` keep 16 bits.
const NARROW_KV: &[&str] = &["fp8", "int8", "fp4", "nvfp4", "mxfp4", "int4", "turboquant", "octave", "ultraquant"];

/// A missed always-win setting is WARN: the launcher still serves, only slower or with a smaller pool.
fn warn_unless(ok: bool) -> Status {
    if ok { Status::Pass } else { Status::Warn }
}

/// The profile's acceptance of the row just added: PASS with the reason echoed. A row that passes anyway says so, so
/// a stale acceptance surfaces.
fn accept(f: &mut Findings, profile: &TargetProfile, id: &str) {
    let (Some(reason), Some(row)) = (profile.day0_accept.get(id), f.items.last_mut()) else { return };
    if row.status == Status::Pass {
        row.detail = format!(
            "accepted, and it passes without the acceptance (accepted by the profile: {reason}): {}",
            row.detail
        );
        row.fix = format!("Drop day0_accept.{id} from the profile: the launcher no longer deviates.");
    } else {
        row.detail = format!("accepted by the profile: {reason} (without it {}: {})", row.status, row.detail);
        row.status = Status::Pass;
    }
}

/// TabbyAPI cache modes of 8 bits or fewer: Q4/Q6/Q8, or ExLlamaV3 `k,v` bit pairs (an NVFP4 side counts) both <= 8.
fn tabby_narrow(mode: &str) -> bool {
    let nvfp4 = |s: &str| s.trim().to_ascii_lowercase().starts_with("nvfp4");
    let bits = |s: &str| s.trim().parse::<u32>().is_ok_and(|b| (1..=8).contains(&b));
    match mode.split_once(',') {
        Some((k, v)) => (bits(k) || nvfp4(k)) && (bits(v) || nvfp4(v)),
        None => nvfp4(mode) || mode.trim().strip_prefix(['Q', 'q']).is_some_and(bits),
    }
}

/// What keys a container's cache by its image: 12 hex characters of a `sha256:` digest, else a tag other than
/// `latest`; None when the image has neither.
fn image_key(image: &str) -> Option<(String, &'static str)> {
    if let Some((_, rest)) = image.split_once("sha256:") {
        let hex: String = rest.chars().take_while(char::is_ascii_hexdigit).collect();
        // An all-zero digest is `init`'s placeholder, not a pin: caches keyed by it are shared by every image.
        return (hex.len() >= 12 && hex.bytes().any(|b| b != b'0')).then(|| (hex[..12].to_ascii_lowercase(), "digest"));
    }
    let name = image.rsplit('/').next().unwrap_or(image);
    let tag = name.split_once(':').map(|(_, t)| t).filter(|t| !t.is_empty() && *t != "latest")?;
    Some((tag.to_string(), "tag"))
}

/// An integer in a JSON config: a number or a numeric string.
fn int(v: &Value) -> Option<u64> {
    v.as_u64().or_else(|| v.as_str().and_then(|s| s.trim().parse().ok()))
}

/// The largest of a list of sizes; None when any is unreadable or there are none.
fn largest<T: AsRef<str>>(sizes: impl Iterator<Item = T>) -> Option<u64> {
    sizes.map(|s| s.as_ref().trim().parse::<u64>().ok()).collect::<Option<Vec<_>>>()?.into_iter().max()
}

impl Branch<'_> {
    /// [`Branch::check`] for a Day-0 row, then the profile's acceptance of it.
    #[allow(clippy::too_many_arguments)]
    fn day0(
        &self,
        f: &mut Findings,
        profile: &TargetProfile,
        id: &str,
        keys: &[&str],
        verdict: Option<Status>,
        detail: String,
        fix: &str,
    ) {
        self.check(f, id, NEED, keys, verdict, detail, fix);
        accept(f, profile, id);
    }

    /// A row read from the container's options rather than the engine's flags. `hidden` says why what it read may
    /// not be the whole story (an unresolved word, an unread env file): WARN, never PASS.
    #[allow(clippy::too_many_arguments)]
    fn container_row(
        &self,
        f: &mut Findings,
        profile: &TargetProfile,
        id: &str,
        (status, detail): (Status, String),
        hidden: Option<&str>,
        line: usize,
        fix: &str,
    ) {
        let (status, detail) = match hidden {
            Some(why) => (Status::Warn, format!("{why}: {detail}")),
            None => (status, detail),
        };
        f.add(&self.id(id), NEED, status, detail).at(format!("{}:{line}", self.launcher)).fix(fix);
        accept(f, profile, id);
    }

    /// A JSON flag (`--compilation-config`, `--speculative-config`): None when absent, Null when it does not parse.
    fn json(&self, key: &str) -> Option<Value> {
        self.val(key).map(|a| serde_json::from_str(a.text()).unwrap_or(Value::Null))
    }

    pub(super) fn day0_vllm(&self, f: &mut Findings, profile: &TargetProfile) {
        let dtype = self.val("--kv-cache-dtype").map(Arg::text);
        let narrow = dtype.is_some_and(|d| NARROW_KV.iter().any(|p| d.trim().to_ascii_lowercase().starts_with(p)));
        self.day0(
            f,
            profile,
            "day0-kv-dtype",
            &["--kv-cache-dtype"],
            Some(warn_unless(narrow)),
            match dtype {
                None => {
                    "no --kv-cache-dtype: the KV cache keeps the model's 16-bit dtype, half the tokens of fp8".into()
                }
                Some(d) if narrow => format!("--kv-cache-dtype={d} (8 bits or fewer)"),
                Some(d) => format!("--kv-cache-dtype={d}: not an 8-bit or narrower type, half the tokens of fp8"),
            },
            "Pass --kv-cache-dtype fp8 (or a narrower type the model supports).",
        );

        let present = |keys: [&'static str; 2]| -> Vec<&'static str> {
            let found: Vec<&str> = keys.into_iter().filter(|k| self.cfg.flags.contains_key(*k)).collect();
            if found.is_empty() { vec![keys[0]] } else { found }
        };
        let off = self.cfg.flags.contains_key("--no-async-scheduling");
        let on = self.enabled("--async-scheduling") && !off;
        self.day0(
            f,
            profile,
            "day0-async-scheduling",
            &present(["--async-scheduling", "--no-async-scheduling"]),
            Some(warn_unless(on)),
            if off {
                "--no-async-scheduling: the next step is not scheduled while the GPU runs this one".into()
            } else if self.val("--async-scheduling").is_some() {
                format!("--async-scheduling={}", self.shown("--async-scheduling"))
            } else {
                "no --async-scheduling: the engine turns it on only where no option conflicts, and falls back to synchronous scheduling silently".into()
            },
            "Pass --async-scheduling: explicit, a conflicting option fails the boot instead of silently slowing it.",
        );

        let disabled = self.cfg.flags.contains_key("--no-enable-chunked-prefill")
            || self.val("--enable-chunked-prefill").is_some_and(|a| !a.enabled());
        let chunked = if self.val("--enable-chunked-prefill").is_some() || disabled {
            format!(
                "--enable-chunked-prefill={}{}",
                self.shown("--enable-chunked-prefill"),
                if self.cfg.flags.contains_key("--no-enable-chunked-prefill") {
                    ", --no-enable-chunked-prefill"
                } else {
                    ""
                }
            )
        } else {
            "chunked prefill left to the engine default (on)".into()
        };
        self.day0(
            f,
            profile,
            "day0-chunked-prefill",
            &present(["--enable-chunked-prefill", "--no-enable-chunked-prefill"]),
            Some(warn_unless(!disabled)),
            if disabled {
                format!("{chunked}: a long prefill runs as one step and stalls every decoding stream")
            } else {
                chunked
            },
            "Remove --no-enable-chunked-prefill (vLLM chunks prefills by default).",
        );

        self.allreduce(f, profile);
        self.cuda_graphs(f, profile);
        match &self.cfg.container {
            Some(c) => {
                self.compile_cache(f, profile, c);
                self.triton_cache(f, profile, c);
            }
            None => {
                f.add(
                    &self.id("day0-compile-cache"),
                    NEED,
                    Status::Skip,
                    "no image: key the cache by the installed engine version",
                )
                .at(format!("{}:{}", self.launcher, self.cfg.line))
                .fix("Point VLLM_CACHE_ROOT at a directory named after the installed vLLM version.");
                accept(f, profile, "day0-compile-cache");
            }
        }
        if self.cfg.flags.contains_key("--reasoning-parser") {
            let what = format!("--reasoning-parser {}", self.shown("--reasoning-parser"));
            self.reasoning_history(f, profile, &what, self.location("--reasoning-parser"));
        }
    }

    pub(super) fn day0_sglang(&self, f: &mut Findings, profile: &TargetProfile) {
        let dtype = self.val("--kv-cache-dtype").map(Arg::text);
        let narrow = dtype.is_some_and(|d| NARROW_KV.iter().any(|p| d.trim().to_ascii_lowercase().starts_with(p)));
        self.day0(
            f,
            profile,
            "day0-kv-dtype",
            &["--kv-cache-dtype"],
            Some(warn_unless(narrow)),
            match dtype {
                None => "no --kv-cache-dtype: SGLang keeps the model's 16-bit KV cache dtype".into(),
                Some(d) if narrow => format!("SGLang --kv-cache-dtype={d} (8 bits or fewer)"),
                Some(d) => format!("SGLang --kv-cache-dtype={d}: not an 8-bit or narrower KV type"),
            },
            "Pass --kv-cache-dtype fp8_e5m2 (or fp8_e4m3 / narrower type the model supports).",
        );
        let chunk_off = self.val("--chunked-prefill-size").is_some_and(|a| matches!(a.text().trim(), "-1" | "0"));
        self.day0(
            f,
            profile,
            "day0-chunked-prefill",
            &["--chunked-prefill-size"],
            Some(warn_unless(!chunk_off)),
            if chunk_off {
                format!(
                    "SGLang --chunked-prefill-size={}: chunked prefill disabled, long prefills stall active decode",
                    self.shown("--chunked-prefill-size")
                )
            } else if self.val("--chunked-prefill-size").is_some() {
                format!("SGLang --chunked-prefill-size={}", self.shown("--chunked-prefill-size"))
            } else {
                "SGLang chunked prefill left to engine default (on)".into()
            },
            "Keep chunked prefill enabled (omit --chunked-prefill-size -1).",
        );
        let no_cg = self.enabled("--disable-cuda-graph");
        self.day0(
            f,
            profile,
            "day0-cuda-graphs",
            &["--disable-cuda-graph"],
            Some(warn_unless(!no_cg)),
            if no_cg {
                "SGLang --disable-cuda-graph: running decode eager without CUDA graphs".into()
            } else {
                "SGLang CUDA graphs enabled (default)".into()
            },
            "Remove --disable-cuda-graph so decode runs inside captured CUDA graphs.",
        );
        self.allreduce(f, profile);
        if self.cfg.flags.contains_key("--reasoning-parser") {
            let what = format!("SGLang --reasoning-parser {}", self.shown("--reasoning-parser"));
            self.reasoning_history(f, profile, &what, self.location("--reasoning-parser"));
        }
    }

    pub(super) fn day0_llama_cpp(&self, f: &mut Findings, profile: &TargetProfile) {
        let is_narrow = |v: Option<&str>| {
            v.is_some_and(|s| {
                let low = s.trim().to_ascii_lowercase();
                low.starts_with("q8")
                    || low.starts_with("q5")
                    || low.starts_with("q4")
                    || low.starts_with("iq4")
                    || NARROW_KV.iter().any(|p| low.starts_with(p))
            })
        };
        let ck = self.val("--cache-type-k").map(Arg::text);
        let cv = self.val("--cache-type-v").map(Arg::text);
        let narrow = is_narrow(ck) && is_narrow(cv);
        self.day0(
            f,
            profile,
            "day0-kv-dtype",
            &["--cache-type-k", "--cache-type-v"],
            Some(warn_unless(narrow)),
            match (ck, cv) {
                (Some(k), Some(v)) if narrow => {
                    format!("llama-server --cache-type-k={k}, --cache-type-v={v} (8 bits or fewer)")
                }
                (None, None) => "no --cache-type-k / --cache-type-v: llama-server defaults to f16 KV cache".into(),
                _ => format!(
                    "llama-server --cache-type-k={}, --cache-type-v={}: at least one KV side stays above 8 bits",
                    self.shown("--cache-type-k"),
                    self.shown("--cache-type-v")
                ),
            },
            "Pass --cache-type-k q8_0 --cache-type-v q8_0 (or narrower quantized KV types verified with KL).",
        );
        if let Some(rf) = self.val("--reasoning-format").map(Arg::text)
            && !rf.eq_ignore_ascii_case("none")
        {
            let what = format!("llama-server --reasoning-format {rf}");
            self.reasoning_history(f, profile, &what, self.location("--reasoning-format"));
        }
    }

    /// Only a tensor-parallel launch all-reduces between GPUs.
    fn allreduce(&self, f: &mut Findings, profile: &TargetProfile) {
        let tp_key = "--tensor-parallel-size";
        let Some(tp) = self.val(tp_key) else { return };
        let n = tp.text().trim().parse::<u64>().ok();
        if n.is_some_and(|n| n < 2) {
            return;
        }
        let over = profile.interconnect.map_or("an undeclared interconnect (profile interconnect)", |i| i.as_str());
        let disabled = self.enabled("--disable-custom-all-reduce");
        let detail = if disabled {
            format!(
                "--disable-custom-all-reduce with tensor parallel {} over {over}: all-reduce falls back to NCCL",
                tp.text()
            )
        } else {
            format!("tensor parallel {} over {over} with vLLM's custom all-reduce", tp.text())
        };
        self.day0(
            f,
            profile,
            "day0-allreduce",
            &["--disable-custom-all-reduce", tp_key],
            n.map(|_| warn_unless(!disabled)),
            detail,
            "Remove --disable-custom-all-reduce; where its kernel cannot run on these GPUs, state why in day0_accept.",
        );
    }

    /// CUDA graphs on, and captured up to the largest decode step: max_num_seqs sequences, each verifying its
    /// speculative tokens.
    fn cuda_graphs(&self, f: &mut Findings, profile: &TargetProfile) {
        let cc = self.json("--compilation-config").unwrap_or(Value::Null);
        let mode = cc.get("cudagraph_mode");
        let no_graphs =
            mode.is_some_and(|m| m.as_str().is_some_and(|s| s.eq_ignore_ascii_case("none")) || int(m) == Some(0));
        let level0 = self.val("--optimization-level").is_some_and(|a| a.text().trim() == "0");
        // Every capture cap given, with how it was written; None where it is not a readable size.
        let mut caps: Vec<(String, Option<u64>, &str)> = Vec::new();
        if let Some(a) = self.val("--max-cudagraph-capture-size") {
            caps.push((
                format!("--max-cudagraph-capture-size {}", a.text()),
                a.text().trim().parse().ok(),
                "--max-cudagraph-capture-size",
            ));
        }
        if let Some(a) = self.val("--cudagraph-capture-sizes") {
            let sizes = a.text().split([' ', ',']).filter(|s| !s.is_empty());
            caps.push((format!("--cudagraph-capture-sizes {}", a.text()), largest(sizes), "--cudagraph-capture-sizes"));
        }
        if let Some(v) = cc.get("max_cudagraph_capture_size") {
            caps.push((format!("max_cudagraph_capture_size {v}"), int(v), "--compilation-config"));
        }
        if let Some(v) = cc.get("cudagraph_capture_sizes") {
            let sizes = v.as_array().map(|a| a.iter().map(|x| int(x).map_or_else(|| "?".into(), |n| n.to_string())));
            caps.push((format!("cudagraph_capture_sizes {v}"), sizes.and_then(largest), "--compilation-config"));
        }
        let mut keys = vec!["--enforce-eager", "--compilation-config", "--optimization-level"];
        let (verdict, detail) = if self.enabled("--enforce-eager") {
            (Some(Status::Fail), "--enforce-eager: no CUDA graphs, every step runs eager".to_string())
        } else if no_graphs {
            keys.swap(0, 1);
            (
                Some(Status::Fail),
                format!(
                    "--compilation-config cudagraph_mode={}: no CUDA graphs",
                    mode.map_or_else(String::new, Value::to_string)
                ),
            )
        } else if level0 && mode.is_none() {
            keys.swap(0, 2);
            (Some(Status::Fail), "--optimization-level 0: no compilation and no CUDA graphs".to_string())
        } else if caps.is_empty() {
            let read = "no --enforce-eager, cudagraph_mode NONE or capture cap: the engine sizes its capture list from --max-num-seqs";
            (Some(Status::Pass), read.to_string())
        } else {
            let mut lead: Vec<&str> = caps.iter().map(|(_, _, k)| *k).collect();
            lead.extend(["--max-num-seqs", "--speculative-config"]);
            lead.extend(keys);
            keys = lead;
            let cap = caps.iter().map(|(_, c, _)| *c).collect::<Option<Vec<_>>>().and_then(|c| c.into_iter().min());
            let seqs = self.number("--max-num-seqs").filter(|n| *n >= 0);
            let spec = match self.json("--speculative-config") {
                None => Some(0),
                Some(v) => v.get("num_speculative_tokens").and_then(int),
            };
            let written: Vec<&str> = caps.iter().map(|(w, _, _)| w.as_str()).collect();
            let shown = |v: Option<String>| v.unwrap_or_else(|| "?".into());
            let need = match (seqs, spec) {
                (Some(s), Some(k)) => Some(s as u64 * (1 + k)),
                _ => None,
            };
            let detail = format!(
                "capture cap {} ({}); need --max-num-seqs {} x (1 + {} speculative tokens) = {}",
                shown(cap.map(|c| c.to_string())),
                written.join(", "),
                shown(seqs.map(|s| s.to_string())),
                shown(spec.map(|k| k.to_string())),
                shown(need.map(|n| n.to_string())),
            );
            match (cap, need) {
                (Some(cap), Some(need)) if cap < need => {
                    (Some(Status::Fail), format!("{detail}: larger steps run uncaptured"))
                }
                (Some(_), Some(_)) => (Some(Status::Pass), detail),
                // A cap with an engine-default batch or an unread speculative width: undecidable here.
                _ => (None, format!("{detail}: not every value is known")),
            }
        };
        self.day0(
            f,
            profile,
            "day0-cuda-graphs",
            &keys,
            verdict,
            detail,
            "Remove --enforce-eager and cudagraph_mode NONE; drop the capture cap, or raise it to --max-num-seqs x (1 + num_speculative_tokens).",
        );
    }

    /// vLLM's compile cache lives in VLLM_CACHE_ROOT, else $XDG_CACHE_HOME/vllm, else ~/.cache/vllm (root's in the
    /// image); vLLM points TorchInductor's cache inside it itself.
    fn compile_cache(&self, f: &mut Findings, profile: &TargetProfile, c: &Container) {
        let env = |k: &str| c.env.get(k).map(|(v, _)| v.trim_end_matches('/').to_string());
        let root = env("VLLM_CACHE_ROOT")
            .or_else(|| env("XDG_CACHE_HOME").map(|x| format!("{x}/vllm")))
            .unwrap_or_else(|| "/root/.cache/vllm".into());
        let (image, image_line) = (&c.image.0, c.image.1);
        let mount = c.covers(&root);
        let shared = "a cache shared across images can load a stale ahead-of-time artifact";
        let (verdict, line) = match (mount, image_key(image)) {
            (None, _) => {
                ((Status::Warn, format!("cache root {root} is not mounted: every boot recompiles")), image_line)
            }
            (Some((host, target, l)), None) => (
                (
                    Status::Warn,
                    format!(
                        "cache root {root} is in mount {host}:{target}, but image {image} has no digest or version tag to key it by: {shared}"
                    ),
                ),
                *l,
            ),
            (Some((host, target, l)), Some((key, what)))
                if host.to_ascii_lowercase().contains(&key.to_ascii_lowercase()) =>
            {
                (
                    (
                        Status::Pass,
                        format!("cache root {root} is in mount {host}:{target}, keyed by the image {what} {key}"),
                    ),
                    *l,
                )
            }
            (Some((host, target, l)), Some((key, what))) => (
                (
                    Status::Warn,
                    format!(
                        "cache root {root} is in mount {host}:{target}, not keyed by the image {what} {key}: {shared}"
                    ),
                ),
                *l,
            ),
        };
        let unresolved =
            is_unresolved(&root) || is_unresolved(image) || mount.is_some_and(|(h, _, _)| is_unresolved(h));
        let hidden = if unresolved || (verdict.0 != Status::Pass && self.cfg.unresolved.is_some()) {
            Some("Unresolved branch/expansion; set profile.env")
        } else if c.env_file && !c.env.contains_key("VLLM_CACHE_ROOT") {
            Some("An --env-file, which is not read, may set VLLM_CACHE_ROOT")
        } else {
            None
        };
        self.container_row(
            f,
            profile,
            "day0-compile-cache",
            verdict,
            hidden,
            line,
            "Bind-mount the cache root from a host directory named after the image digest, e.g. -v \"$CACHE_ROOT/vllm-${IMAGE_DIGEST#sha256:}\":/root/.cache.",
        );
    }

    fn triton_cache(&self, f: &mut Findings, profile: &TargetProfile, c: &Container) {
        let (verdict, line, unresolved) = match c.env.get("TRITON_CACHE_DIR") {
            None => match c.covers("/root/.triton") {
                Some((host, target, ml)) => (
                    (
                        Status::Pass,
                        format!("TRITON_CACHE_DIR unset; default /root/.triton is inside mount {host}:{target}"),
                    ),
                    *ml,
                    is_unresolved(host),
                ),
                None => (
                    (
                        Status::Warn,
                        "TRITON_CACHE_DIR unset: Triton defaults to ~/.triton, outside the mounted cache".to_string(),
                    ),
                    c.image.1,
                    self.cfg.unresolved.is_some(),
                ),
            },
            Some((dir, l)) => match c.covers(dir) {
                Some((host, target, _)) => (
                    (Status::Pass, format!("TRITON_CACHE_DIR={dir} is inside mount {host}:{target}")),
                    *l,
                    is_unresolved(dir) || is_unresolved(host),
                ),
                None => (
                    (
                        Status::Warn,
                        format!(
                            "TRITON_CACHE_DIR={dir} is outside every mount: Triton recompiles its kernels at each boot"
                        ),
                    ),
                    *l,
                    is_unresolved(dir) || self.cfg.unresolved.is_some(),
                ),
            },
        };
        let hidden = if unresolved {
            Some("Unresolved branch/expansion; set profile.env")
        } else if c.env_file && !c.env.contains_key("TRITON_CACHE_DIR") {
            Some("An --env-file, which is not read, may set TRITON_CACHE_DIR")
        } else {
            None
        };
        self.container_row(
            f,
            profile,
            "day0-triton-cache",
            verdict,
            hidden,
            line,
            "Pass -e TRITON_CACHE_DIR=/root/.cache/triton (a directory inside the mounted cache).",
        );
    }

    /// A reasoning model's history rule is declared, so check's reasoning-history row (N13) enforces the template's
    /// retention.
    fn reasoning_history(&self, f: &mut Findings, profile: &TargetProfile, what: &str, at: String) {
        let rule = profile.reasoning_history.map_or("undeclared", |r| r.as_str());
        f.add(
            &self.id("day0-reasoning-history"),
            NEED,
            warn_unless(profile.reasoning_history.is_some()),
            format!("{what}; profile reasoning_history={rule}"),
        )
        .at(at)
        .fix("Declare the template's reasoning_history in the profile so check's reasoning-history row (N13) enforces it.");
        accept(f, profile, "day0-reasoning-history");
    }

    pub(super) fn day0_tabby(&self, f: &mut Findings, profile: &TargetProfile) {
        let mode = self.val("cache_mode").map(Arg::text);
        let narrow = mode.is_some_and(tabby_narrow);
        self.day0(
            f,
            profile,
            "day0-kv-dtype",
            &["cache_mode"],
            Some(warn_unless(narrow)),
            match mode {
                None => "no cache_mode: TabbyAPI keeps an FP16 cache, half the tokens of 8-bit".into(),
                Some(m) if narrow => format!("TabbyAPI cache_mode={m} (8 bits or fewer)"),
                Some(m) => format!("TabbyAPI cache_mode={m}: not 8 bits or fewer, half the tokens of 8-bit"),
            },
            "Set model.cache_mode to Q8 or 8,8 (or narrower).",
        );
        // More than one GPU in the split (a zero share holds no layers).
        if let Some(split) = self.val("gpu_split") {
            let text = split.text();
            let shares: Option<Vec<f64>> = text
                .trim()
                .trim_start_matches('[')
                .trim_end_matches(']')
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| s.parse().ok())
                .collect();
            let gpus = shares.map(|s| s.iter().filter(|g| **g > 0.0).count());
            if gpus.is_none_or(|n| n >= 2) {
                let tp = self.val("tensor_parallel").is_some_and(|a| a.text().eq_ignore_ascii_case("true"));
                self.day0(
                    f,
                    profile,
                    "day0-tensor-parallel",
                    &["tensor_parallel", "gpu_split"],
                    gpus.map(|_| warn_unless(tp)),
                    format!(
                        "gpu_split {text} spans {} GPUs; tensor_parallel={}",
                        gpus.map_or_else(|| "?".into(), |n| n.to_string()),
                        self.shown("tensor_parallel")
                    ),
                    "Set model.tensor_parallel: true: a layer split runs the GPUs one after another.",
                );
            }
        }
        // TabbyAPI's reasoning switch is its parser; a profile may name one too.
        let reasons = self.val("reasoning").is_some_and(|a| a.text().eq_ignore_ascii_case("true"));
        if reasons || profile.reasoning_parser.is_some() {
            let what = format!(
                "TabbyAPI reasoning={}, profile reasoning_parser={}",
                self.shown("reasoning"),
                profile.reasoning_parser.as_deref().unwrap_or("none")
            );
            self.reasoning_history(f, profile, &what, self.location("reasoning"));
        }
    }
}
