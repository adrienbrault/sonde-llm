//! The workload a receipt records ([`Workload`]): what a run asked the server to do, as named components with the
//! values in effect (after the served window capped them), and their sha256. Two runs of one profile against one
//! server get one hash: the per-run nonce that keeps prefixes uncached, every salt derived from it, and the filler
//! words per token calibrated on salted text are left out, as are a measure block's seed, index and arm (its
//! `prompts_sha256` and comparability key carry those). `history` and `diff` name the components that differ.

use std::collections::BTreeSet;

use serde_json::{Map, Value, json};

use super::receipt::{ChangeClass, Workload};
use super::specbench::{self, BenchPrompt};
use super::{PREFILL_REPS, bench_request, code_ctx, measure, prefill, qualify_request};
use crate::check::Ctx;
use crate::cliff;
use crate::schema::ContentKind;

/// Fixed inputs of the prompt builders whose output [`generator`] hashes: long enough that the samples draw every
/// filler word, code identifier and operator (a test holds them to it), so an edit to any of them moves the hash.
const SAMPLE: &str = "sonde-llm-workload";
const SAMPLE_WORDS: usize = 2048;
const SAMPLE_LINES: usize = 400;

/// sha256 of the prompt builders' output on fixed inputs: a change to the synthetic text, a template or a task line
/// moves it, so the hash follows the code that writes the prompts instead of a version someone must remember to bump.
fn generator(samples: Value) -> String {
    measure::sha256_json(&samples)
}

/// The settings every request of the run shares: the request builder with its per-request length left out (the keys
/// that differ between two lengths: `max_tokens` and `bench.length_field`), so an extra that pins a length stays.
fn request_with(build: fn(&Ctx, u64) -> Map<String, Value>, ctx: &Ctx) -> Value {
    let (a, b) = (build(ctx, 1), build(ctx, 2));
    Value::Object(a.into_iter().filter(|(k, v)| b.get(k) == Some(v)).collect())
}

/// The prompts kept for the floor (after `bench.floor_categories`): their categories, how many, and a hash of them
/// as every mode consumes them (`specbench::Strata`: by category, in dataset order within one), so a reorder across
/// categories that sends the same requests keeps the hash.
fn prompts(prompts: &[BenchPrompt]) -> Value {
    let categories: BTreeSet<&str> = prompts.iter().map(|p| p.category.as_str()).collect();
    json!({"categories": categories, "count": prompts.len(), "sha256": specbench::consumed_sha256(prompts)})
}

fn common(
    ctx: &Ctx,
    mode: &str,
    build: fn(&Ctx, u64) -> Map<String, Value>,
    generator: String,
    kept: &[BenchPrompt],
) -> Map<String, Value> {
    let mut c = Map::new();
    c.insert("mode".into(), json!(mode));
    c.insert("generator".into(), json!(generator));
    c.insert("api".into(), json!("chat"));
    c.insert("request".into(), request_with(build, ctx));
    c.insert("length_field".into(), json!(ctx.profile.bench.length_field));
    c.insert("prompts".into(), prompts(kept));
    c
}

/// A qualify run: its floor levels (ascending, deduplicated) on the kept prompts.
pub(crate) fn qualify(ctx: &Ctx, kept: &[BenchPrompt], levels: &[u32]) -> Workload {
    let cfg = &ctx.profile.bench;
    let top = levels.last().copied().unwrap_or(1);
    let samples = json!({
        "floor": specbench::floor_message(SAMPLE_WORDS, SAMPLE, "task"),
        "long": cliff::prompt(SAMPLE_WORDS, SAMPLE),
        "code": code_ctx::code_prompt(SAMPLE_LINES, SAMPLE),
        "ramp": prefill::ramp_prompt(SAMPLE_WORDS, SAMPLE),
        "ramp_task": prefill::ramp_task_prompt(SAMPLE_WORDS, SAMPLE, "task"),
    });
    let mut c = common(ctx, "qualify", qualify_request, generator(samples), kept);
    let cl = specbench::cycle_len(kept);
    let mut floor_obj = Map::new();
    floor_obj.insert("concurrency".into(), json!(levels));
    if cfg.floor_cycles.is_some() {
        let req_c1 = specbench::floor_requests_for(cfg, cl, 1);
        let non_c1: Vec<(u32, usize)> = levels
            .iter()
            .copied()
            .filter(|&lvl| lvl > 1)
            .map(|lvl| (lvl, specbench::floor_requests_for(cfg, cl, lvl)))
            .collect();
        let first_req = non_c1.first().map_or_else(|| specbench::floor_requests_for(cfg, cl, 2), |&(_, n)| n);
        floor_obj.insert("requests_c1".into(), json!(req_c1));
        floor_obj.insert("requests".into(), json!(first_req));
        if non_c1.iter().any(|&(_, n)| n != first_req) {
            let by_c: Map<String, Value> = non_c1.into_iter().map(|(lvl, n)| (format!("c{lvl}"), json!(n))).collect();
            floor_obj.insert("requests_by_concurrency".into(), Value::Object(by_c));
        }
    } else {
        floor_obj.insert("requests_c1".into(), json!(cfg.floor_requests_c1));
        floor_obj.insert("requests".into(), json!(cfg.floor_requests));
    }
    floor_obj.insert("max_tokens".into(), json!(cfg.floor_max_tokens));
    floor_obj.insert("prefix_tokens".into(), json!(cfg.floor_prefix_tokens));
    c.insert("floor".into(), Value::Object(floor_obj));
    let deep_levels = specbench::deep_levels(cfg);
    let deep_max = specbench::deep_max_tokens(cfg);
    let deep = (!deep_levels.is_empty()).then(|| specbench::deep_context(ctx).ok()).flatten().map(|tokens| {
        let mut obj = if cfg.dataset.is_some() {
            // Uses the top-level `prompts` component already recorded above.
            json!({
                "context_tokens": tokens,
                "requests": cfg.floor_deep_requests.max(1),
                "max_tokens": deep_max,
                "prompt_set": "dataset",
            })
        } else {
            let thinking = specbench::thinking_builtin();
            json!({
                "context_tokens": tokens,
                "requests": cfg.floor_deep_requests.max(1),
                "max_tokens": deep_max,
                "prompt_set": specbench::THINKING_PROMPT_SET_ID,
                "prompts_sha256": specbench::consumed_sha256(&thinking),
            })
        };
        if deep_levels != [1]
            && let Some(m) = obj.as_object_mut()
        {
            m.insert("concurrency".into(), json!(deep_levels));
        }
        obj
    });
    c.insert("floor_deep".into(), deep.unwrap_or(Value::Null));
    let long = specbench::long_context(ctx, top).ok().map(|tokens| {
        json!({"concurrency": top, "context_tokens": tokens, "requests": specbench::floor_long_requests_for(cfg, cl, top)})
    });
    c.insert("floor_long".into(), long.unwrap_or(Value::Null));
    let ceiling: BTreeSet<u32> = [1, top].into();
    let mut ceiling_obj = Map::new();
    ceiling_obj.insert("concurrency".into(), json!(ceiling));
    ceiling_obj.insert("context_tokens".into(), json!(code_ctx::context_tokens(ctx)));
    ceiling_obj.insert("max_tokens".into(), json!(cfg.code_gen_tokens));
    ceiling_obj.insert("rounds".into(), json!(cfg.ceiling_rounds));
    if cfg.ceiling_shared_prefix && top > 1 {
        ceiling_obj.insert("shared_prefix".into(), json!(true));
    }
    c.insert("ceiling".into(), Value::Object(ceiling_obj));
    let rungs = prefill::ramp_targets(cliff::window(ctx), cfg.prefill_tokens, cfg.prefill_ramp.as_deref());
    let prefill = if rungs.is_empty() {
        json!({"cold_tokens": prefill::cold_tokens(ctx), "repetitions": PREFILL_REPS, "max_tokens": 1})
    } else {
        let mut pf = Map::new();
        pf.insert("depths".into(), json!(rungs));
        pf.insert("max_tokens".into(), json!(cfg.prefill_decode_tokens.max(1)));
        if cfg.prefill_decode_tokens > 1
            && let Some(eff) = prefill::effective_decode_min_depth(&rungs, cfg.prefill_decode_min_depth)
            && eff > rungs[0]
        {
            pf.insert("decode_min_depth".into(), json!(eff));
        }
        Value::Object(pf)
    };
    c.insert("prefill".into(), prefill);
    let vision = ctx.vision_expected().then(|| {
        use crate::check::vision::{INGEST_HEIGHT, INGEST_IMAGES, INGEST_WIDTH};
        let images = INGEST_IMAGES.min(ctx.profile.min_images.max(1));
        json!({"images": images, "width": INGEST_WIDTH, "height": INGEST_HEIGHT})
    });
    c.insert("vision".into(), vision.unwrap_or(Value::Null));
    if cfg.run_workloads || !cfg.workloads.is_empty() {
        let cases = if cfg.workloads.is_empty() { super::workloads::builtin() } else { cfg.workloads.clone() };
        c.insert("workloads".into(), json!(cases));
    }
    Workload::new(c)
}

/// A sweep: its whole `bench.sweep` section and the fresh prefix every request carries.
pub(crate) fn sweep(ctx: &Ctx, kept: &[BenchPrompt]) -> Workload {
    let bench = &ctx.profile.bench;
    let samples = json!({"floor": specbench::floor_message(SAMPLE_WORDS, SAMPLE, "task")});
    let mut c = common(ctx, "sweep", qualify_request, generator(samples), kept);
    c.insert("prefix_tokens".into(), json!(bench.floor_prefix_tokens));
    c.insert("sweep".into(), json!(bench.sweep));
    Workload::new(c)
}

/// A measure block: its shapes, steady-window settings and change class (which decides whether passes share
/// prompts).
pub(crate) fn measure(ctx: &Ctx, kept: &[BenchPrompt], class: ChangeClass) -> Workload {
    let bench = &ctx.profile.bench;
    let question = BenchPrompt { category: "sample".into(), text: "task".into() };
    let samples = json!({
        "prose": measure::prompt(ContentKind::Prose, SAMPLE_WORDS, SAMPLE, &question),
        "code": measure::prompt(ContentKind::Code, SAMPLE_LINES, SAMPLE, &question),
    });
    let mut c = common(ctx, "measure", bench_request, generator(samples), kept);
    c.insert("shapes".into(), json!(bench.shapes));
    c.insert("skip_steps".into(), json!(bench.skip_steps));
    c.insert("continuous_usage".into(), json!(bench.continuous_usage));
    c.insert("class".into(), json!(class.as_str()));
    Workload::new(c)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http::{Client, Deadline};
    use crate::schema::TargetProfile;

    fn ctx(profile: Value, window: Option<u64>) -> Ctx {
        let profile: TargetProfile = serde_json::from_value(profile).unwrap();
        let client = Client::new("http://127.0.0.1:9/v1", "m", None, 1.0, Deadline::after(1.0)).unwrap();
        Ctx::new(client, profile, false, window)
    }

    fn kept(ctx: &Ctx) -> Vec<BenchPrompt> {
        super::super::prompts(ctx).unwrap()
    }

    fn workload(profile: Value) -> Workload {
        let c = ctx(profile, Some(131_072));
        qualify(&c, &kept(&c), &[1, 4])
    }

    #[test]
    fn one_profile_gives_one_hash_and_each_setting_names_itself() {
        let base = json!({"model": "m", "bench": {"request": {"ignore_eos": true}}});
        let a = workload(base.clone());
        assert_eq!(a, workload(base.clone()));
        assert!(a.sha256.starts_with("sha256:") && a.short().len() == 8);
        // The default floor keeps writing and reasoning; an empty list keeps every category.
        let mut every = base.clone();
        every["bench"]["floor_categories"] = json!([]);
        let b = workload(every);
        assert_ne!(a.sha256, b.sha256);
        assert_eq!(a.differences(&b), ["prompts.categories", "prompts.count", "prompts.sha256"]);
        assert_eq!(a.get("prompts.categories"), Some(&json!(["reasoning", "writing"])));
        for (key, value, path) in [
            ("floor_requests_c1", json!(5), "floor.requests_c1"),
            ("prefill_ramp", json!([4096]), "prefill.depths"),
            ("request", json!({"ignore_eos": true, "top_p": 0.9}), "request.top_p"),
            ("length_field", json!("min_tokens"), "length_field"),
        ] {
            let mut p = base.clone();
            p["bench"][key] = value;
            assert_eq!(a.differences(&workload(p)), [path], "{key}");
        }
        // The served window caps the effective sizes, so it is part of the workload.
        let c = ctx(base, Some(65_536));
        let small = qualify(&c, &kept(&c), &[1, 4]);
        assert!(a.differences(&small).contains(&"ceiling.context_tokens".to_string()), "{:?}", a.differences(&small));
    }

    #[test]
    fn the_length_field_leaves_the_shared_request_and_a_pinned_length_stays() {
        let c = ctx(json!({"model": "m", "bench": {"length_field": "min_tokens", "request": {"seed": 1}}}), None);
        assert_eq!(request_with(bench_request, &c), json!({"stream": true, "temperature": 0, "seed": 1}));
        assert_eq!(
            request_with(qualify_request, &c),
            json!({"stream": true, "temperature": 1.0, "top_p": 0.95, "seed": 1})
        );
        let greedy = ctx(json!({"model": "m", "bench": {"request": {"temperature": 0}}}), None);
        assert_eq!(request_with(qualify_request, &greedy), json!({"stream": true, "temperature": 0}));
        let pinned = ctx(json!({"model": "m", "cliff": {"request": {"max_tokens": 64}}}), None);
        assert_eq!(request_with(bench_request, &pinned)["max_tokens"], json!(64));
        assert_eq!(request_with(qualify_request, &pinned)["max_tokens"], json!(64));
    }

    #[test]
    fn the_generator_samples_draw_every_word_identifier_and_operator() {
        use crate::workload::{BIN_OPS, IDENTS, PROSE};
        let text = |v: Value| v[0]["content"].as_str().unwrap().to_string();
        let words = |t: &str| -> BTreeSet<String> {
            t.split(|ch: char| !ch.is_ascii_alphabetic()).filter(|w| !w.is_empty()).map(String::from).collect()
        };
        let q = BenchPrompt { category: "c".into(), text: "q".into() };
        // Every sample [`generator`] hashes draws every vocabulary entry, so an edit to any of them moves the hash.
        let prose = [
            text(specbench::floor_message(SAMPLE_WORDS, SAMPLE, "task")),
            text(cliff::prompt(SAMPLE_WORDS, SAMPLE)),
            text(prefill::ramp_prompt(SAMPLE_WORDS, SAMPLE)),
            text(measure::prompt(ContentKind::Prose, SAMPLE_WORDS, SAMPLE, &q)),
        ];
        for t in &prose {
            let drawn: BTreeSet<&str> = t.split_whitespace().collect();
            let missing: Vec<&str> = PROSE.split_whitespace().filter(|w| !drawn.contains(w)).collect();
            assert!(missing.is_empty(), "filler words never drawn: {missing:?}");
        }
        let code = [
            text(code_ctx::code_prompt(SAMPLE_LINES, SAMPLE)),
            text(measure::prompt(ContentKind::Code, SAMPLE_LINES, SAMPLE, &q)),
        ];
        for t in &code {
            let drawn = words(t);
            let missing: Vec<&&str> = IDENTS.iter().filter(|i| !drawn.contains(**i)).collect();
            assert!(missing.is_empty(), "identifiers never drawn: {missing:?}");
            let missing: Vec<&&str> = BIN_OPS.iter().filter(|o| !t.contains(&format!(") {o} "))).collect();
            assert!(missing.is_empty(), "operators never drawn: {missing:?}");
        }
    }

    #[test]
    fn prompts_hash_as_they_are_consumed() {
        let p = |c: &str, t: &str| BenchPrompt { category: c.into(), text: t.into() };
        let hash = |v: &[BenchPrompt]| prompts(v)["sha256"].clone();
        let base = [p("w", "w1"), p("r", "r1"), p("w", "w2"), p("r", "r2")];
        // The same requests in another file order: one hash.
        assert_eq!(hash(&base), hash(&[p("w", "w1"), p("w", "w2"), p("r", "r1"), p("r", "r2")]));
        // Another order within a category sends other prompts first: another hash.
        assert_ne!(hash(&base), hash(&[p("w", "w2"), p("r", "r1"), p("w", "w1"), p("r", "r2")]));
        assert_eq!(prompts(&base)["categories"], json!(["r", "w"]));
    }

    #[test]
    fn modes_differ_and_a_measure_seed_is_not_workload() {
        let c = ctx(json!({"model": "m"}), None);
        let (q, s) = (qualify(&c, &kept(&c), &[1]), sweep(&c, &kept(&c)));
        assert!(q.differences(&s).starts_with(&["ceiling".to_string()]), "{:?}", q.differences(&s));
        let m = |class| measure(&c, &kept(&c), class);
        assert_eq!(m(ChangeClass::Identical), m(ChangeClass::Identical));
        assert_eq!(m(ChangeClass::Identical).differences(&m(ChangeClass::Numerics)), ["class"]);
        // A kernel block sends identical's prompts but is its own class.
        assert_eq!(m(ChangeClass::Kernel).differences(&m(ChangeClass::Identical)), ["class"]);
    }

    #[test]
    fn ceiling_shared_prefix_moves_fingerprint_only_when_enabled_and_shares_base() {
        let base = json!({"model": "m", "bench": {"request": {"ignore_eos": true}}});
        let a = workload(base.clone());
        assert_eq!(a.get("ceiling.shared_prefix"), None);

        let mut shared = base;
        shared["bench"]["ceiling_shared_prefix"] = json!(true);
        let b = workload(shared);
        assert_ne!(a.sha256, b.sha256);
        assert_eq!(a.differences(&b), ["ceiling.shared_prefix"]);
        assert_eq!(b.get("ceiling.shared_prefix"), Some(&json!(true)));

        let p0 =
            code_ctx::code_prompt_shared(300, "s-shared", 100, "s-tail-0")[0]["content"].as_str().unwrap().to_string();
        let p1 =
            code_ctx::code_prompt_shared(300, "s-shared", 100, "s-tail-1")[0]["content"].as_str().unwrap().to_string();
        let common = p0.bytes().zip(p1.bytes()).take_while(|(x, y)| x == y).count();
        assert!(common * 100 / p0.len().max(1) >= 65, "shared prefix too short: {common}/{}", p0.len());
        assert_ne!(p0, p1, "per-stream tails must remain distinct");
    }

    #[test]
    fn floor_deep_concurrency_preserves_default_hash_and_distinguishes_multistream() {
        let base = json!({"model": "m", "bench": {"request": {"ignore_eos": true}}});
        let a = workload(base.clone());
        assert_eq!(a.get("floor_deep.concurrency"), None);

        // Explicit [1] matches default [1] bit-for-bit.
        let mut c1 = base.clone();
        c1["bench"]["floor_deep_concurrency"] = json!([1]);
        assert_eq!(workload(c1).sha256, a.sha256);

        // Multi-stream [1, 8] records floor_deep.concurrency and produces a distinct fingerprint.
        let mut multi = base.clone();
        multi["bench"]["floor_deep_concurrency"] = json!([1, 8]);
        let b = workload(multi);
        assert_ne!(a.sha256, b.sha256);
        assert_eq!(a.differences(&b), ["floor_deep.concurrency"]);
        assert_eq!(b.get("floor_deep.concurrency"), Some(&json!([1, 8])));
    }

    #[test]
    fn tier2_options_preserve_default_hash_and_record_when_enabled() {
        let base = json!({"model": "m", "bench": {"request": {"ignore_eos": true}}});
        let a = workload(base.clone());
        // Explicit nulls match omitted defaults bit-for-bit (zero baseline invalidation).
        let mut explicit_null = base.clone();
        explicit_null["bench"]["floor_deep_max_tokens"] = json!(null);
        explicit_null["bench"]["floor_cycles"] = json!(null);
        explicit_null["bench"]["prefill_decode_min_depth"] = json!(null);
        assert_eq!(a.sha256, workload(explicit_null).sha256);

        // Separate floor_deep_max_tokens moves floor_deep.max_tokens (and on a tight 128K window, frees room
        // for floor_deep.context_tokens too because deep_context reserves deep_max_tokens).
        let mut deep_cap = base.clone();
        deep_cap["bench"]["floor_deep_max_tokens"] = json!(512);
        assert_eq!(a.differences(&workload(deep_cap.clone())), ["floor_deep.context_tokens", "floor_deep.max_tokens"]);
        let wide_base = ctx(base.clone(), Some(262_144));
        let wide_cap = ctx(deep_cap, Some(262_144));
        assert_eq!(
            qualify(&wide_base, &kept(&wide_base), &[1, 4]).differences(&qualify(&wide_cap, &kept(&wide_cap), &[1, 4])),
            ["floor_deep.max_tokens"]
        );

        // floor_cycles moves effective floor request counts cleanly.
        let mut cycles = base.clone();
        cycles["bench"]["floor_cycles"] = json!(2);
        let diffs = a.differences(&workload(cycles));
        assert!(diffs.contains(&"floor.requests".to_string()), "{diffs:?}");
        assert!(diffs.contains(&"floor.requests_c1".to_string()), "{diffs:?}");
        assert!(diffs.contains(&"floor_long.requests".to_string()), "{diffs:?}");

        // prefill_decode_min_depth below all rungs is a no-op (does not move hash);
        // above the first rung records prefill.decode_min_depth.
        let mut noop_depth = base.clone();
        noop_depth["bench"]["prefill_decode_min_depth"] = json!(1024);
        assert_eq!(a.sha256, workload(noop_depth).sha256);

        let mut gated_depth = base;
        gated_depth["bench"]["prefill_decode_min_depth"] = json!(65_536);
        assert_eq!(a.differences(&workload(gated_depth)), ["prefill.decode_min_depth"]);
    }
}
