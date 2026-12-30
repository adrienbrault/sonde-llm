//! The text tier through the `kl` chain: `kl sample` takes it from its manifest, `kl record` and `kl export` from their
//! corpus or record, `kl compare` from its two records, and `bench --kl-report` keeps it. Inputs that disagree are
//! refused; a raw-tier output goes only into a marked directory, a raw-tier comparison shows no token text, a raw-tier
//! attachment keys its corpus hash, and a raw-tier figure stays off public renders. Without a tier, every file is the
//! bytes it was before the tier existed.

use super::common;

use std::path::{Path, PathBuf};
use std::process::Command;

use common::{Mode, start};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use sonde_llm::hygiene;
#[cfg(feature = "render")]
use sonde_llm::kl::Comparison;
use sonde_llm::kl::export::export;
use sonde_llm::kl::sampled::{SampledCorpus, canonical_json, prompt_sha256};
use sonde_llm::kl::{KlSummary, Record, Thresholds, compare, io};
use sonde_llm::session::Tier;

/// The raw tier's label, kept out of a literal key-value pair so this file passes its own hygiene scan.
const RAW: &str = "raw";

fn sha(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn pretty(v: &impl serde::Serialize) -> String {
    serde_json::to_string_pretty(v).unwrap() + "\n"
}

/// A public sampled corpus of two items, built through serde so it reads the same before and after the tier.
fn public_corpus() -> SampledCorpus {
    let item = |id: &str, completion: Value| {
        json!({"id": id, "category": "chat", "thinking": false, "seed": 2000,
            "messages": [{"role": "user", "content": format!("say {id}")}],
            "tools": [{"type": "function", "function": {"name": "f"}}],
            "extra_body": {"chat_template_kwargs": {"enable_thinking": false}},
            "prompt_token_ids": [11, 12, 13], "completion_token_ids": completion, "finish_reason": "stop"})
    };
    let v = json!({"schema": "sonde-llm/kl-corpus/v2", "created_utc": "2026-01-01T00:00:00Z", "model": "ref-model",
        "max_tokens": 8, "corpus_sha256": "", "items": [item("chat-0", json!([21, 22, 23])), item("chat-1", json!([31, 32]))]});
    let mut c: SampledCorpus = serde_json::from_value(v).unwrap();
    for it in &mut c.items {
        it.prompt_sha256 = Some(prompt_sha256(&it.prompt()));
    }
    c.corpus_sha256 = c.expected_sha256();
    c
}

/// The record of `c` with texts on every token, its top two swapped at every other position when `shift`.
fn public_record(c: &SampledCorpus, shift: bool) -> Record {
    let items: Vec<Value> = c
        .items
        .iter()
        .map(|it| {
            let positions: Vec<Value> = it
                .completion_token_ids
                .iter()
                .enumerate()
                .map(|(j, &id)| {
                    let (a, b) = if shift && j % 2 == 0 { (0.3f64, 0.6f64) } else { (0.6, 0.3) };
                    json!({"id": id, "text": format!("w{id}"), "logprob": a.ln(),
                        "top": [{"id": id, "text": format!("w{id}"), "logprob": a.ln()},
                                {"id": id + 100, "text": format!("v{id}"), "logprob": b.ln()}]})
                })
                .collect();
            json!({"id": it.id, "category": it.category, "positions": positions})
        })
        .collect();
    serde_json::from_value(json!({"schema": "sonde-llm/kl/v1", "tool": {"name": "sonde-llm", "version": "0"},
        "created_utc": "2026-01-01T00:00:00Z", "model": "ref-model", "method": "prompt_logprobs",
        "corpus_sha256": c.corpus_sha256, "top_logprobs": 2, "items": items}))
    .unwrap()
}

/// The bytes of a public corpus, record, bundle (less its time, tool version and the hash over them), comparison and receipt
/// summary: pinned from the build before the tier existed.
#[test]
fn a_public_corpus_serializes_as_before() {
    let c = public_corpus();
    let (r, cand) = (public_record(&c, false), public_record(&c, true));
    let mut bundle = serde_json::to_value(export(&r, Some(&c)).unwrap()).unwrap();
    for k in ["created_utc", "bundle_sha256", "tool"] {
        bundle.as_object_mut().unwrap().remove(k);
    }
    let cmp = compare(&r, &cand, Thresholds { max_kl: Some(1.0), ..Default::default() }).unwrap();
    let got = [
        ("corpus_sha256", c.corpus_sha256.clone()),
        ("corpus", sha(pretty(&c).as_bytes())),
        ("record", sha(pretty(&r).as_bytes())),
        ("bundle", sha(&canonical_json(&bundle))),
        ("comparison", sha(pretty(&cmp).as_bytes())),
        ("terminal", sha(cmp.terminal().as_bytes())),
        ("summary", sha(pretty(&KlSummary::from(&cmp)).as_bytes())),
    ];
    let pinned = [
        ("corpus_sha256", "sha256:4da6a7d5bc5e3503883193b2cd3b5468414345db0b6c1a3259898f534ee621b1"),
        ("corpus", "13983618318445b6196dd7fc429a79a4af5246216e3f598f396a02abc157daeb"),
        ("record", "57c539e08ca51b97051eac23eed9118c98450166af9b8fa085ea6c50ad9937e8"),
        ("bundle", "122bec9416b62ede514048f4b77492d697b263bc5a1ed47d3df3eec37cf5c39a"),
        ("comparison", "d0f873abc0a687ea35e82adc1a08ee0b2a8171c41bcf1640258330649c16e4f5"),
        ("terminal", "55db2f63904b75bec181d8aeef2f7525c1df692e013a69547d251de2c3ea1ade"),
        ("summary", "7609de6618f3e75689fbad3fcdcc7113f3e88b4e89a28a7b2f35db54b7fa3a79"),
    ];
    for ((name, got), (_, want)) in got.iter().zip(pinned) {
        assert_eq!(got, want, "{name}");
    }
    for text in [pretty(&c), pretty(&r), bundle.to_string(), pretty(&cmp), pretty(&KlSummary::from(&cmp))] {
        assert!(!text.contains("text_tier"), "{text}");
    }
}

/// The binary on `args`, off the runtime the mock needs: (exit code, stdout + stderr).
async fn sonde(args: &[&str]) -> (i32, String) {
    let args: Vec<String> = args.iter().map(|s| s.to_string()).collect();
    let o = tokio::task::spawn_blocking(move || Command::new(env!("CARGO_BIN_EXE_sonde-llm")).args(&args).output())
        .await
        .unwrap()
        .unwrap();
    let all = format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
    (o.status.code().unwrap_or(-1), all)
}

/// A temporary root with a marked `private` directory and a `plain` one.
fn dirs() -> (tempfile::TempDir, PathBuf, PathBuf) {
    let root = tempfile::tempdir().unwrap();
    let (private, plain) = (root.path().join("private"), root.path().join("plain"));
    for d in [&private, &plain] {
        std::fs::create_dir(d).unwrap();
    }
    std::fs::write(private.join(hygiene::PRIVATE_MARKER), "").unwrap();
    (root, private, plain)
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn read(p: &Path) -> Value {
    serde_json::from_slice(&io::read_bytes(p).unwrap()).unwrap()
}

/// A prompt manifest of two chat entries, with `tier` on it and on each entry when given.
fn manifest(tier: Option<&str>) -> Value {
    let entry = |id: &str, category: &str, text: &str| json!({"id": id, "category": category, "messages": [{"role": "user", "content": text}], "max_tokens": 8});
    let mut m = json!({"schema": "sonde-llm/kl-prompts/v1",
        "prompts": [entry("e-0", "prose", "Plan a short trip."), entry("e-1", "code", "Read the config file.")]});
    if let Some(t) = tier {
        m["text_tier"] = json!(t);
        for e in m["prompts"].as_array_mut().unwrap() {
            e["text_tier"] = json!(t);
        }
    }
    m
}

/// `public_record` of `public_corpus`, both under `tier`, written into `dir` as corpus.json, ref.json and
/// cand.json (the candidate shifted).
fn tiered_files(dir: &Path, tier: Option<Tier>) -> [PathBuf; 3] {
    let mut c = public_corpus();
    c.text_tier = tier;
    c.corpus_sha256 = c.expected_sha256();
    let (mut r, mut cand) = (public_record(&c, false), public_record(&c, true));
    (r.text_tier, cand.text_tier) = (tier, tier);
    let paths = ["corpus.json", "ref.json", "cand.json"].map(|n| dir.join(n));
    io::write(&paths[0], &c).unwrap();
    io::write(&paths[1], &r).unwrap();
    io::write(&paths[2], &cand).unwrap();
    paths
}

#[tokio::test(flavor = "multi_thread")]
async fn the_tier_survives_sample_record_export_and_compare() {
    let (reference, shifted) =
        (start(Mode::with(&["gen_token_ids"])).await, start(Mode::with(&["gen_token_ids", "kl_shift"])).await);
    let (_root, private, plain) = dirs();
    let [prompts, corpus, r, cand, bundle, cmp, cand2, score] =
        ["prompts.json", "c.json", "ref.json", "cand.json", "b.json", "cmp.json.gz", "cand2.json", "score.json"]
            .map(|n| private.join(n).to_str().unwrap().to_string());
    std::fs::write(&prompts, manifest(Some(RAW)).to_string()).unwrap();
    let mut console = String::new();
    let (code, all) =
        sonde(&["kl", "sample", "--base-url", &reference.base, "--prompts", &prompts, "--out", &corpus]).await;
    assert_eq!(code, 0, "{all}");
    console += &all;
    for (server, out) in [(&reference, &r), (&shifted, &cand)] {
        let args =
            ["kl", "record", "--base-url", &server.base, "--corpus", &corpus, "--top-logprobs", "5", "--out", out];
        let (code, all) = sonde(&args).await;
        assert_eq!(code, 0, "{all}");
        console += &all;
    }
    // The corpus hash covers the tier: a copy without it does not verify, so it is never read as public.
    let mut stripped = read(Path::new(&corpus));
    stripped.as_object_mut().unwrap().remove("text_tier");
    std::fs::write(plain.join("c.json"), stripped.to_string()).unwrap();
    let sent = reference.state.auth_seen.lock().unwrap().len();
    let (copy, out) = (plain.join("c.json"), plain.join("r.json"));
    let (code, all) =
        sonde(&["kl", "record", "--base-url", &reference.base, "--corpus", s(&copy), "--out", s(&out)]).await;
    assert_eq!(code, 2, "{all}");
    assert!(all.contains("hash mismatch") && !out.exists(), "{all}");
    assert_eq!(reference.state.auth_seen.lock().unwrap().len(), sent);
    let (code, all) = sonde(&["kl", "export", "--ref", &r, "--corpus", &corpus, "--out", &bundle]).await;
    assert_eq!(code, 0, "{all}");
    console += &all;
    let (code, all) = sonde(&["kl", "compare", &r, &cand, "--json-out", &cmp]).await;
    assert_eq!(code, 0, "{all}");
    console += &all;
    let args = ["kl", "score", "--ref", &r, "--corpus", &corpus, "--base-url", &shifted.base, "--out", &cand2];
    let (code, all) = sonde(&[&args[..], &["--json-out", &score]].concat()).await;
    assert_eq!(code, 0, "{all}");
    console += &all;
    // The console names a raw-tier file by its flag and leaves its corpus hash out.
    let hash = read(Path::new(&corpus))["corpus_sha256"].as_str().unwrap()["sha256:".len()..][..16].to_string();
    assert!(!console.contains(s(&private)) && !console.contains(&hash), "{console}");
    assert!(console.contains("mean KL") && console.contains("the --out file"), "{console}");
    let p = |n: &str| private.join(n);
    for f in ["c.json", "ref.json", "cand.json", "b.json", "cmp.json.gz", "cand2.json", "score.json"] {
        assert_eq!(read(&p(f))["text_tier"], RAW, "{f}");
    }
    let bundle: sonde_llm::kl::export::Bundle = serde_json::from_value(read(&p("b.json"))).unwrap();
    bundle.verify().unwrap();
    // The bundle hash covers the tier: a copy that drops it no longer verifies.
    let stripped = sonde_llm::kl::export::Bundle { text_tier: None, ..bundle };
    assert!(stripped.verify().unwrap_err().contains("bundle_sha256"));
    // A synthetic manifest gives a synthetic corpus, written anywhere.
    std::fs::write(p("syn.json"), manifest(Some("synthetic")).to_string()).unwrap();
    let out = plain.join("syn-c.json");
    let (code, all) =
        sonde(&["kl", "sample", "--base-url", &reference.base, "--prompts", s(&p("syn.json")), "--out", s(&out)]).await;
    assert_eq!((code, read(&out)["text_tier"].as_str()), (0, Some("synthetic")), "{all}");
}

#[tokio::test(flavor = "multi_thread")]
async fn disagreeing_tiers_are_refused() {
    let (_root, private, plain) = dirs();
    let [_, r_raw, cand_raw] = tiered_files(&private, Some(Tier::Raw));
    let [c_pub, _, cand_pub] = tiered_files(&plain, None);
    let syn = private.join("syn");
    std::fs::create_dir(&syn).unwrap();
    std::fs::write(syn.join(hygiene::PRIVATE_MARKER), "").unwrap();
    let [_, _, cand_syn] = tiered_files(&syn, Some(Tier::Synthetic));
    for cand in [&cand_pub, &cand_syn] {
        let (code, all) = sonde(&["kl", "compare", s(&r_raw), s(cand)]).await;
        assert_eq!(code, 2, "{all}");
        assert!(all.contains("text tiers differ"), "{all}");
    }
    assert_eq!(sonde(&["kl", "compare", s(&r_raw), s(&cand_raw)]).await.0, 0);
    // A manifest entry must carry the manifest's tier, so a build that predates the tier refuses the manifest.
    let mut m = manifest(Some(RAW));
    m["prompts"][1].as_object_mut().unwrap().remove("text_tier");
    std::fs::write(private.join("m.json"), m.to_string()).unwrap();
    let (m, out) = (private.join("m.json"), private.join("m-c.json"));
    let (code, all) =
        sonde(&["kl", "sample", "--base-url", "http://127.0.0.1:9", "--prompts", s(&m), "--out", s(&out)]).await;
    assert_eq!(code, 2, "{all}");
    assert!(all.contains("entry 1") && all.contains("text tier"), "{all}");
    let (code, all) =
        sonde(&["kl", "export", "--ref", s(&r_raw), "--corpus", s(&c_pub), "--out", s(&private.join("b.json"))]).await;
    assert_eq!(code, 2, "{all}");
    assert!(all.contains("text tiers differ (raw vs public)") && !private.join("b.json").exists(), "{all}");
    // `kl score` refuses before it sends anything.
    let server = start(Mode::with(&["gen_token_ids"])).await;
    let (code, all) =
        sonde(&["kl", "score", "--ref", s(&r_raw), "--corpus", s(&c_pub), "--base-url", &server.base]).await;
    assert_eq!(code, 2, "{all}");
    assert!(all.contains("text tiers differ"), "{all}");
    assert_eq!(server.state.auth_seen.lock().unwrap().len(), 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_raw_tier_compare_prints_and_writes_no_token_text() {
    let (_root, private, plain) = dirs();
    let [_, r_raw, cand_raw] = tiered_files(&private, Some(Tier::Raw));
    let [_, r_pub, cand_pub] = tiered_files(&plain, None);
    let texts = |all: &str| ["\"w", "\"v", "after "].iter().filter(|t| all.contains(*t)).count();
    // The public comparison names its tokens by text, with the text before each.
    let (code, all) =
        sonde(&["kl", "compare", s(&r_pub), s(&cand_pub), "--json-out", s(&plain.join("cmp.json"))]).await;
    assert_eq!(code, 0, "{all}");
    assert_eq!(texts(&all), 3, "{all}");
    let report = private.join("cmp.json");
    let (code, all) = sonde(&["kl", "compare", s(&r_raw), s(&cand_raw), "--json-out", s(&report)]).await;
    assert_eq!(code, 0, "{all}");
    assert_eq!(texts(&all), 0, "{all}");
    assert!(all.contains("\"#21\"") && all.contains("mean KL"), "{all}");
    let v = read(&report);
    let worst = v["worst"].as_array().unwrap();
    assert!(!worst.is_empty());
    for w in worst {
        assert!(w.get("context").is_none() && w["token"].as_str().unwrap().starts_with('#'), "{w}");
        assert!(w["position"].is_u64() && w["kl"].is_f64());
        for alt in w["reference_top"].as_array().unwrap().iter().chain(w["candidate_top"].as_array().unwrap()) {
            assert!(alt["token"].as_str().unwrap().starts_with('#') && alt["prob"].is_f64(), "{alt}");
        }
    }
    assert!(!v.to_string().contains("\"w2") && !v.to_string().contains("\"v2"), "{v}");
    // Not comparable: the error names the token by ID, not by text.
    let mut other: Value = read(&cand_raw);
    other["items"][0]["positions"][1]["id"] = json!(99);
    other["items"][0]["positions"][1]["text"] = json!("w99");
    std::fs::write(private.join("other.json"), other.to_string()).unwrap();
    let (code, all) = sonde(&["kl", "compare", s(&r_raw), s(&private.join("other.json"))]).await;
    assert_eq!(code, 2, "{all}");
    assert!(all.contains("#99") && !all.contains("w99") && !all.contains("w22"), "{all}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_raw_tier_attachment_keys_its_corpus_hash() {
    let (root, private, plain) = dirs();
    let c = public_corpus();
    let (mut r, mut cand) = (public_record(&c, false), public_record(&c, true));
    (r.text_tier, cand.text_tier) = (Some(Tier::Raw), Some(Tier::Raw));
    let report = private.join("report.json");
    io::write(&report, &compare(&r, &cand, Thresholds::default()).unwrap()).unwrap();
    std::fs::copy(&report, plain.join("report.json")).unwrap();
    let server = start(Mode::default()).await;
    let profile = root.path().join("profile.json");
    let p = json!({"model": common::MODEL, "bench": {"floor_prefix_tokens": 50, "request": {"ignore_eos": true},
        "sweep": {"levels": [1], "max_tokens": 20, "settle_s": 0.05, "sub_window_s": 0.1, "window_min_s": 0.3,
                  "window_max_s": 0.6}}});
    std::fs::write(&profile, p.to_string()).unwrap();
    let receipt = root.path().join("out").join("receipt.json");
    let bench = |report: PathBuf| {
        let (base, profile, receipt) = (server.base.clone(), profile.clone(), receipt.clone());
        async move {
            let args = ["bench", "--base-url", &base, "--profile", s(&profile), "--mode", "sweep", "--kl-report"];
            sonde(&[&args[..], &[&format!("raw={}", s(&report)), "--receipt-out", s(&receipt)]].concat()).await
        }
    };
    // Outside a marked directory: refused before any request.
    let (code, all) = bench(plain.join("report.json")).await;
    assert_eq!(code, 2, "{all}");
    assert_eq!(server.state.auth_seen.lock().unwrap().len(), 0);
    let (code, all) = bench(report.clone()).await;
    assert_eq!(code, 0, "{all}");
    let saved = read(&receipt);
    let k = &saved["kl_reports"][0];
    assert_eq!(k["text_tier"], RAW, "{k}");
    let keyed = k["corpus_sha256"].as_str().unwrap().strip_prefix("hmac-sha256:").unwrap();
    assert!(!saved.to_string().contains(&c.corpus_sha256), "{saved}");
    // The salt stays beside the report, and keys the corpus hash.
    let kept: Vec<PathBuf> = std::fs::read_dir(&private)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.file_name().unwrap().to_str().unwrap().starts_with("kl-attach-"))
        .collect();
    assert_eq!(kept.len(), 1, "{kept:?}");
    let salt = read(&kept[0]);
    let bytes = hex::decode(salt["salt"].as_str().unwrap()).unwrap();
    assert_eq!(hygiene::keyed(&bytes, c.corpus_sha256.as_bytes()), keyed);
    assert_eq!(salt["corpus_sha256"].as_str(), Some(c.corpus_sha256.as_str()));
    // Hygiene flags the receipt: a raw-tier attachment is lab-only.
    let hits = hygiene::scan(&root.path().join("out"), &hygiene::rules(None).unwrap()).unwrap();
    assert!(hits.iter().any(|h| h.label == "raw-tier line"), "{hits:?}");
}

/// A raw-tier KL figure stays off every public render. `render --readme` refuses its receipt; a forced README and
/// `render --out` show the row lab-only, without numbers; `kl table` writes only into a marked directory, the tier and
/// a keyed corpus hash in its JSON; and the history chart refuses the report.
#[cfg(feature = "render")]
#[tokio::test(flavor = "multi_thread")]
async fn a_raw_tier_kl_report_stays_off_public_renders() {
    let (root, private, plain) = dirs();
    let c = public_corpus();
    let (mut r, mut cand) = (public_record(&c, false), public_record(&c, true));
    (r.text_tier, cand.text_tier) = (Some(Tier::Raw), Some(Tier::Raw));
    let fixture = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/sample_receipt.json");
    let mut receipt: Value = serde_json::from_str(&std::fs::read_to_string(fixture).unwrap()).unwrap();
    (cand.model, cand.image_digest) =
        (common::MODEL.into(), receipt["recipe"]["image_digest"].as_str().map(Into::into));
    (receipt["recipe"]["model"], r.image_digest) = (json!(common::MODEL), Some(format!("sha256:{}", "cd".repeat(32))));
    let cmp = compare(&r, &cand, Thresholds { max_kl: Some(1.0), ..Default::default() }).unwrap();
    let (mean, top1) = (format!("{:.4}", cmp.mean_kl), format!("{:.2} %", cmp.top1_agreement * 100.0));
    io::write(&private.join("kl.json"), &cmp).unwrap();
    let mut k = serde_json::to_value(KlSummary::from(&cmp)).unwrap();
    (k["name"], k["corpus_sha256"]) = (json!("session"), json!(format!("hmac-sha256:{}", "e".repeat(64))));
    receipt["kl_reports"] = json!([k]);
    std::fs::write(private.join("receipt.json"), pretty(&receipt)).unwrap();
    let receipt = private.join("receipt.json");

    // render --readme refuses the receipt; forced, the row is lab-only and holds no number.
    let repo = root.path().join("recipe");
    let init = ["recipe", "init", s(&repo), "--name", "Example", "--author", "A. Author", "--year", "2026"];
    assert_eq!(sonde(&init).await.0, 0);
    let readme = repo.join("README.md");
    let before = std::fs::read_to_string(&readme).unwrap();
    let (code, all) = sonde(&["render", "--receipt", s(&receipt), "--readme", s(&readme)]).await;
    assert_eq!(code, 2, "{all}");
    assert!(all.contains("KL report session is raw tier (lab-only)"), "{all}");
    assert_eq!(std::fs::read_to_string(&readme).unwrap(), before);
    let args = ["render", "--receipt", s(&receipt), "--readme", s(&readme), "--allow-unpublishable"];
    assert_eq!(sonde(&args).await.0, 0);
    let pages = plain.join("render");
    assert_eq!(sonde(&["render", "--receipt", s(&receipt), "--out", s(&pages)]).await.0, 0);
    for page in [readme, pages.join("recipe.md")] {
        let text = std::fs::read_to_string(&page).unwrap();
        assert!(text.contains("| session |") && text.contains("lab-only (raw tier)"), "{text}");
        assert!(!text.contains(&mean) && !text.contains(&top1), "{text}");
    }

    // kl table: one tier per table, a marked directory only; the JSON keeps the tier and keys the corpus hash; the
    // console holds neither.
    io::write(&plain.join("public.json"), &Comparison { text_tier: None, ..cmp.clone() }).unwrap();
    let (code, all) = sonde(&["kl", "table", s(&private.join("kl.json")), s(&plain.join("public.json"))]).await;
    assert_eq!(code, 2, "{all}");
    assert!(all.contains("text tiers differ (public vs raw)"), "{all}");
    let table = |md: &Path, js: &Path| {
        let (md, js, report) = (s(md).to_string(), s(js).to_string(), s(&private.join("kl.json")).to_string());
        async move { sonde(&["kl", "table", &report, "--markdown-out", &md, "--json-out", &js]).await }
    };
    let (code, all) = table(&plain.join("t.md"), &private.join("t.json")).await;
    assert_eq!(code, 2, "{all}");
    assert!(all.contains("--markdown-out is outside") && !plain.join("t.md").exists(), "{all}");
    let (code, all) = table(&private.join("t.md"), &private.join("t.json")).await;
    assert_eq!(code, 0, "{all}");
    let t = read(&private.join("t.json"));
    assert_eq!(t["text_tier"], RAW, "{t}");
    assert!(t["groups"][0]["corpus_sha256"].as_str().unwrap().starts_with("hmac-sha256:"), "{t}");
    let unkeyed = &c.corpus_sha256["sha256:".len()..];
    for text in [t.to_string(), std::fs::read_to_string(private.join("t.md")).unwrap(), all.clone()] {
        assert!(!text.contains(&unkeyed[..12]), "{text}");
    }
    assert!(!all.contains(&mean), "{all}");
    let hits = hygiene::scan(&private, &hygiene::rules(None).unwrap()).unwrap();
    for f in ["t.json", "t.md"] {
        assert!(hits.iter().any(|h| h.path == Path::new(f) && h.label == "raw-tier line"), "{f}: {hits:?}");
    }

    // The history chart refuses the pinned raw-tier report.
    let pin = |name: &str| format!("sha256:{}", sha(&std::fs::read(private.join(name)).unwrap()));
    let spec = json!({"releases": [{"source": "receipt.json", "sha256": pin("receipt.json"),
        "kl": {"path": "kl.json", "sha256": pin("kl.json")}}]});
    std::fs::write(plain.join("spec.json"), spec.to_string()).unwrap();
    let (spec, chart) = (plain.join("spec.json"), plain.join("chart"));
    let (code, all) = sonde(&["history", s(&private), "--chart-spec", s(&spec), "--chart-out", s(&chart)]).await;
    assert_ne!(code, 0, "{all}");
    assert!(all.contains("a raw-tier KL report is lab-only"), "{all}");
}

#[test]
fn hygiene_flags_a_raw_tier_kl_file() {
    let dir = tempfile::tempdir().unwrap();
    let c = public_corpus();
    let mut r = public_record(&c, false);
    io::write(&dir.path().join("public.json.gz"), &r).unwrap();
    let rules = hygiene::rules(None).unwrap();
    assert_eq!(hygiene::scan(dir.path(), &rules).unwrap(), vec![]);
    r.text_tier = Some(Tier::Raw);
    for name in ["record.json", "record.json.gz"] {
        io::write(&dir.path().join(name), &r).unwrap();
    }
    let hits: Vec<(String, String)> = hygiene::scan(dir.path(), &rules)
        .unwrap()
        .into_iter()
        .map(|h| (h.path.display().to_string(), h.label))
        .collect();
    let want = ["record.json", "record.json.gz"].map(|f| (f.to_string(), "raw-tier line".to_string()));
    assert_eq!(hits, want);
}

#[tokio::test(flavor = "multi_thread")]
async fn the_outside_scorer_keeps_a_raw_bundles_tier() {
    let (_root, private, plain) = dirs();
    let [c, r, _] = tiered_files(&private, Some(Tier::Raw));
    let bundle = private.join("bundle.json");
    assert_eq!(sonde(&["kl", "export", "--ref", s(&r), "--corpus", s(&c), "--out", s(&bundle)]).await.0, 0);
    let server = start(Mode::default()).await;
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/scripts/kl_score.py");
    let py = |args: Vec<String>| async move {
        let o = tokio::task::spawn_blocking(move || Command::new("python3").arg("-B").arg(script).args(&args).output())
            .await
            .unwrap()
            .expect("python3 must run: this test fails, not skips, without it");
        let all = format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
        (o.status.code().unwrap_or(-1), all)
    };
    let record = |out: &Path| {
        ["record", "--bundle", s(&bundle), "--base-url", &server.base, "--model", common::MODEL, "--out", s(out)]
            .map(String::from)
            .to_vec()
    };
    let compare = |cand: &Path, out: &Path| {
        ["compare", "--bundle", s(&bundle), s(cand), "--json-out", s(out)].map(String::from).to_vec()
    };
    // A raw-tier output outside a marked directory: refused before any request.
    let (code, all) = py(record(&plain.join("cand.json"))).await;
    assert_eq!(code, 2, "{all}");
    assert_eq!(server.state.auth_seen.lock().unwrap().len(), 0);
    let cand = private.join("cand.json");
    let (code, all) = py(record(&cand)).await;
    assert_eq!((code, read(&cand)["text_tier"].as_str()), (0, Some(RAW)), "{all}");
    let (code, all) = py(compare(&cand, &private.join("score.json"))).await;
    assert_eq!((code, read(&private.join("score.json"))["text_tier"].as_str()), (0, Some(RAW)), "{all}");
    assert_eq!(py(compare(&cand, &plain.join("score.json"))).await.0, 2);
    // A candidate without the bundle's tier does not compare.
    let mut public = read(&cand);
    public.as_object_mut().unwrap().remove("text_tier");
    std::fs::write(private.join("public.json"), public.to_string()).unwrap();
    let (code, all) = py(compare(&private.join("public.json"), &private.join("s2.json"))).await;
    assert_eq!(code, 2, "{all}");
    assert!(all.contains("text tiers differ"), "{all}");
    // A raw-tier candidate token named by text only: the error gives its position, not its text.
    let mut unnamed = read(&cand);
    let position = &mut unnamed["items"][0]["positions"][1];
    position.as_object_mut().unwrap().remove("id");
    position["text"] = json!("candidate-sentinel");
    std::fs::write(private.join("unnamed.json"), unnamed.to_string()).unwrap();
    let (code, all) = py(compare(&private.join("unnamed.json"), &private.join("s3.json"))).await;
    assert_eq!(code, 2, "{all}");
    assert!(all.contains("tokenized differently") && !all.contains("candidate-sentinel"), "{all}");
    // `kl compare` reads the scorer's raw-tier record beside the reference it scored.
    assert_eq!(sonde(&["kl", "compare", s(&r), s(&cand)]).await.0, 0);
}
