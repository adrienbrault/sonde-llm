//! Release-history figures from selected, validated measurements. Only the public projection below reaches SVG.
mod plot;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use crate::kl::sampled::sha256_hex as digest;
use anyhow::{Context, Result, bail, ensure};
use chrono::{DateTime, Utc};
use serde::Deserialize;

use super::{card, history};
use crate::bench::receipt::{CellKind, Receipt};
use crate::schema::config_err;

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Spec {
    title: Option<String>,
    aggregate_concurrency: Option<u32>,
    ttft_concurrency: Option<u32>,
    allow_mixed_models: bool,
    floor_noise_pct: Option<f64>,
    prefill_noise_pct: Option<f64>,
    kl_noise_nats: Option<f64>,
    releases: Vec<Selection>,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Selection {
    source: String,
    sha256: Option<String>,
    legacy: bool,
    label: Option<String>,
    floor_method: Option<String>,
    prefill_method: Option<String>,
    kl_method: Option<String>,
    floor_band_pct: Option<f64>,
    prefill_band_pct: Option<f64>,
    kl_band: Option<f64>,
    kl: Option<PinnedFile>,
    kl_nats: Option<f64>,
    boot_log: Option<PinnedFile>,
    score: Option<ScoreLink>,
    projection: Option<PinnedFile>,
    arms: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PinnedFile {
    path: PathBuf,
    sha256: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ScoreLink {
    path: PathBuf,
    sha256: String,
    /// Chart index of the base, starting at one. Both selected releases must also declare their score arm names.
    base: usize,
    /// Expected original measure-block hashes, one [baseline, candidate] pair per block index.
    pairs: Vec<[String; 2]>,
}

#[derive(Default)]
struct Values {
    decode: Option<f64>,
    aggregate: Option<f64>,
    ttft: Option<f64>,
    tail: Option<f64>,
}

#[derive(Default)]
struct Row {
    date: String,
    label: String,
    legacy: bool,
    mean_decode: bool,
    projection: Option<Projection>,
    floor: BTreeMap<u32, Values>,
    prefill: Option<f64>,
    pool: Option<f64>,
    kl: Option<f64>,
    score: Option<ScorePoint>,
    floor_method: Option<String>,
    prefill_method: Option<String>,
    kl_method: Option<String>,
    floor_band_pct: Option<f64>,
    prefill_band_pct: Option<f64>,
    kl_band: Option<f64>,
    // The fingerprint is separate from editorial method names. A human label cannot mask a recorded change.
    fingerprint: Option<String>,
    cold: Option<bool>,
    excluded: usize,
}

/// A recipe may publish a separately modeled estimate for a change between two pinned releases.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Projection {
    schema: String,
    baseline_sha256: String,
    candidate_sha256: String,
    profile: String,
    saved_s_per_request_hour: f64,
    sensitivity_low: f64,
    sensitivity_high: f64,
}

struct ScorePoint {
    decision: String,
    modeled: Option<f64>,
    insufficient: bool,
    value: f64,
    coverage: f64,
    low: Option<f64>,
    high: Option<f64>,
    speed_only: bool,
    pairs: u64,
    base: usize,
}

fn within(root: &Path, relative: &Path) -> Result<PathBuf> {
    ensure!(relative.is_relative(), "chart source must be relative to the results directory");
    let path = root.join(relative).canonicalize().with_context(|| relative.display().to_string())?;
    ensure!(path.starts_with(root), "chart source outside results directory: {}", relative.display());
    Ok(path)
}

fn clean_label(s: &str) -> Result<String> {
    ensure!(!s.trim().is_empty() && !s.chars().any(char::is_control), "empty or multiline chart label");
    Ok(s.trim().to_owned())
}

fn receipt_row(r: &Receipt, e: &history::Entry) -> Result<Row> {
    let mut prefill = Vec::new();
    let mut row = Row {
        pool: r.kv_pool_tokens.map(|n| n as f64 / 1e6),
        fingerprint: r.workload.as_ref().map(|w| {
            let prompts = r
                .prompt_set
                .as_ref()
                .map(|p| p.sha256.as_str())
                .or_else(|| w.components.get("prompts")?.get("sha256")?.as_str())
                .unwrap_or("");
            format!("{}:{prompts}", w.sha256)
        }),
        cold: e.prefill_tok_s.map(|_| e.prefill_cold),
        ..Default::default()
    };
    for c in &r.cells {
        let eligible = c.requests >= c.concurrency
            && c.gen_tokens_p50.zip(c.max_tokens).is_none_or(|(generated, max)| generated >= max as f64)
            && c.errors == 0
            && c.early_stops == 0
            && c.pressure.as_ref().and_then(|p| p.preemptions).is_none_or(|p| p <= 0.0);
        if matches!(c.kind, CellKind::Floor | CellKind::Prefill) {
            ensure!(
                c.concurrency > 0
                    && c.ttft_s_p50.zip(c.ttft_s_p99).is_none_or(|(median, tail)| tail >= median)
                    && [c.ttft_s_p50, c.ttft_s_p99, c.decode_tok_s_p50, c.decode_aggregate_tok_s, c.prefill_tok_s]
                        .into_iter()
                        .flatten()
                        .all(|v| v >= 0.0 && v.is_finite()),
                "invalid measured cell {}",
                c.id
            );
        }
        match c.kind {
            CellKind::Floor if !c.id.starts_with("sampled@") => {
                let values = if eligible {
                    Values {
                        decode: c.decode_tok_s_p50,
                        aggregate: c.decode_aggregate_tok_s,
                        ttft: c.ttft_s_p50.map(|s| s * 1000.0),
                        tail: c.ttft_s_p99.map(|s| s * 1000.0),
                    }
                } else {
                    row.excluded += 1;
                    Values::default()
                };
                ensure!(
                    row.floor.insert(c.concurrency, values).is_none(),
                    "multiple floor cells at c{}",
                    c.concurrency
                );
            }
            CellKind::Prefill => {
                if !eligible {
                    row.excluded += 1;
                } else if c.cached_tokens_p50.is_some_and(|n| n > 0.0) != e.prefill_cold
                    && let Some(rate) = c.prefill_tok_s
                {
                    prefill.push(rate);
                }
            }
            _ => {}
        }
    }
    row.prefill = crate::stats::mean(&prefill);
    Ok(row)
}

fn legacy_row(e: &history::LegacyEntry) -> Row {
    Row {
        legacy: true,
        mean_decode: e.floor.iter().any(|c| c.decode_tok_s_mean.is_some()),
        pool: e.kv_pool_tokens.map(|n| n as f64 / 1e6),
        prefill: e.prefill_tok_s,
        kl: e.mean_kl,
        floor: e
            .floor
            .iter()
            .map(|c| {
                (
                    c.concurrency,
                    Values {
                        decode: c.decode_tok_s_p50.or(c.decode_tok_s_mean),
                        aggregate: c.decode_aggregate_tok_s,
                        ttft: c.ttft_s_p50.map(|s| s * 1000.0),
                        tail: c.ttft_s_p99.map(|s| s * 1000.0),
                    },
                )
            })
            .collect(),
        ..Default::default()
    }
}

#[derive(Deserialize)]
struct ScoreFile {
    decision: String,
    insufficient: bool,
    modeled: Option<Coverage>,
    schema: String,
    profile: Profile,
    inputs: Arms,
    coverage: Option<Coverage>,
    score: Option<Score>,
}
#[derive(Deserialize)]
struct Profile {
    sha256: String,
}
#[derive(Deserialize)]
struct Arms {
    pairs: usize,
    blocks: Vec<BlockHash>,
    base: String,
    candidate: String,
    pairs_used: u64,
}
#[derive(Deserialize)]
struct BlockHash {
    sha256: String,
}

#[derive(Deserialize)]
struct Coverage {
    share: f64,
}
#[derive(Deserialize)]
struct Score {
    covered_saved_s_per_request_hour: Option<f64>,
    lower_bound: Option<f64>,
    upper_bound: Option<f64>,
    speed_only: bool,
}

fn same<T: PartialEq>(first: &mut Option<T>, value: T, error: &str) -> Result<()> {
    if let Some(prior) = first {
        ensure!(*prior == value, "{error}");
    } else {
        *first = Some(value);
    }
    Ok(())
}

pub fn write(dir: &Path, history: &history::History, spec_path: Option<&Path>, out: &Path) -> Result<()> {
    let root = dir.canonicalize()?;
    let mut provenance = Vec::new();
    let spec: Spec = if let Some(path) = spec_path {
        let bytes = std::fs::read(path)?;
        provenance.push(format!("spec={}", digest(&bytes)));
        serde_json::from_slice(&bytes).context("invalid chart spec")?
    } else {
        Spec {
            releases: history
                .receipts
                .iter()
                .rev()
                .filter(|e| e.mode == "qualify")
                .map(|e| Selection { source: e.path.clone(), ..Default::default() })
                .collect(),
            ..Default::default()
        }
    };
    ensure!(!spec.releases.is_empty(), "no selected qualification measurements");
    let validate_pct = |v: Option<f64>, name: &str| -> Result<Option<f64>> {
        if let Some(p) = v {
            ensure!(p.is_finite() && (0.0..=50.0).contains(&p), "invalid {name}");
            return Ok((p > 0.0).then_some(p));
        }
        Ok(None)
    };
    let validate_nats = |v: Option<f64>, name: &str| -> Result<Option<f64>> {
        if let Some(n) = v {
            ensure!(n.is_finite() && n >= 0.0, "invalid {name}");
            return Ok((n > 0.0).then_some(n));
        }
        Ok(None)
    };
    let default_floor_band = validate_pct(spec.floor_noise_pct, "floor_noise_pct")?;
    let default_prefill_band = validate_pct(spec.prefill_noise_pct, "prefill_noise_pct")?;
    let default_kl_band = validate_nats(spec.kl_noise_nats, "kl_noise_nats")?;
    let title = clean_label(spec.title.as_deref().unwrap_or(if spec_path.is_some() {
        "Serving history"
    } else {
        "Qualification runs"
    }))?;
    let (mut cohort, mut profile, mut kl_method, mut previous) = (None, None, None, None);
    let mut projection_profile = None;
    let mut seen = BTreeSet::new();
    let (mut rows, mut floor_method, mut prefill_method, mut kl_method_label) = (Vec::new(), None, None, None);
    let (mut floor_band, mut prefill_band, mut kl_band) = (default_floor_band, default_prefill_band, default_kl_band);
    for (i, pick) in spec.releases.iter().enumerate() {
        let path = within(&root, Path::new(&pick.source))?;
        let bytes = std::fs::read(&path)?;
        let hash = digest(&bytes);
        ensure!(seen.insert(hash.clone()), "duplicate chart measurement: {}", pick.source);
        ensure!(pick.sha256.as_ref().is_none_or(|s| *s == hash), "stale chart source: {}", pick.source);
        provenance.push(format!("row{}={hash}", i + 1));
        let (mut row, model, variant, time, label) = if pick.legacy {
            ensure!(pick.sha256.is_some() && pick.label.is_some(), "legacy chart rows need sha256 and label");
            let e = history
                .legacy_summaries
                .iter()
                .find(|e| e.path == pick.source && e.sha256 == hash[7..])
                .context("selected legacy summary missing or invalid")?;
            let mut levels = BTreeSet::new();
            ensure!(
                !(e.floor.iter().any(|c| c.decode_tok_s_p50.is_some())
                    && e.floor.iter().any(|c| c.decode_tok_s_mean.is_some())),
                "a legacy row must use a consistent per-stream statistic"
            );
            for c in &e.floor {
                ensure!(
                    c.concurrency > 0
                        && levels.insert(c.concurrency)
                        && c.ttft_s_p50.zip(c.ttft_s_p99).is_none_or(|(median, tail)| tail >= median)
                        && [
                            c.decode_tok_s_p50,
                            c.decode_tok_s_mean,
                            c.decode_aggregate_tok_s,
                            c.ttft_s_p50,
                            c.ttft_s_p99,
                            e.prefill_tok_s
                        ]
                        .into_iter()
                        .flatten()
                        .all(|v| v >= 0.0 && v.is_finite()),
                    "invalid legacy floor cell"
                );
            }
            (legacy_row(e), &e.model, e.variant.as_deref().unwrap_or("base"), &e.measured_utc, &e.release)
        } else {
            let e = history
                .receipts
                .iter()
                .find(|e| e.path == pick.source && e.sha256 == hash[7..] && e.mode == "qualify")
                .with_context(|| format!("selected qualify receipt missing or invalid: {}", pick.source))?;
            let receipt: Receipt = serde_json::from_slice(&bytes)?;
            let mut row = receipt_row(&receipt, e)?;
            if let Some(log) = &pick.boot_log {
                let file = within(&root, &log.path)?;
                ensure!(
                    pick.sha256.is_some() && file.parent() == path.parent(),
                    "select the pinned receipt and the matching boot log from its run directory"
                );
                let bytes = std::fs::read(file)?;
                ensure!(digest(&bytes) == log.sha256, "stale boot log");
                let tokens = crate::bootaudit::audit(std::str::from_utf8(&bytes)?)
                    .kv
                    .tokens
                    .context("boot log has no KV capacity")?;
                ensure!(
                    receipt.kv_pool_tokens.is_none_or(|n| n == tokens),
                    "boot log disagrees with receipt KV capacity"
                );
                provenance.push(format!("row{}-boot={}", i + 1, log.sha256));
                row.pool = Some(tokens as f64 / 1e6);
            }
            if let Some(kl) = &pick.kl {
                let file = within(&root, &kl.path)?;
                let k = crate::kl::io::read_comparison(&file).map_err(config_err)?;
                ensure!(!crate::session::is_raw(k.text_tier), "a raw-tier KL report is lab-only: it is never charted");
                ensure!(
                    k.candidate_model == e.model
                        && k.candidate_image_digest.as_ref().zip(e.image_digest.as_ref()).is_some_and(|(a, b)| a == b),
                    "KL report belongs to another candidate"
                );
                ensure!(
                    k.reference_image_digest.is_some() && k.positions > 0 && k.mean_kl.is_finite() && k.mean_kl >= 0.0,
                    "invalid KL comparison"
                );
                same(
                    &mut kl_method,
                    (
                        k.reference_model,
                        k.reference_label,
                        k.reference_image_digest,
                        k.corpus_sha256,
                        k.top_logprobs,
                        k.methods,
                        k.matched_by,
                    ),
                    "KL reference, corpus or method changed",
                )?;
                ensure!(
                    digest(&std::fs::read(file)?) == kl.sha256 && pick.sha256.is_some(),
                    "KL comparison and selected receipt require matching pins"
                );
                provenance.push(format!("row{}-kl={}", i + 1, kl.sha256));
                row.kl = Some(k.mean_kl);
            } else if let Some(kl_nats) = pick.kl_nats {
                ensure!(kl_nats.is_finite() && kl_nats >= 0.0, "invalid kl_nats");
                row.kl = Some(kl_nats);
            }
            ensure!(pick.kl.is_none() || pick.kl_nats.is_none(), "specify either kl sidecar or kl_nats, not both");
            (row, &e.model, e.variant.as_str(), &e.created_utc, &e.release)
        };
        ensure!(
            !pick.legacy || (pick.kl.is_none() && pick.score.is_none() && pick.boot_log.is_none()),
            "legacy summaries cannot bind sidecars"
        );
        if !spec.allow_mixed_models {
            same(
                &mut cohort,
                (model.clone(), variant.to_string()),
                "mixed models or variants: select one with --chart-spec",
            )?;
        }
        let measured = DateTime::parse_from_rfc3339(time)?.with_timezone(&Utc);
        ensure!(previous.is_none_or(|time| time <= measured), "chart selections must be oldest first");
        previous = Some(measured);
        let date = measured.format("%Y-%m-%d").to_string();
        row.date.clone_from(&date);
        row.label = clean_label(pick.label.as_ref().or(label.as_ref()).unwrap_or(&date))?;
        if let Some(name) = &pick.floor_method {
            floor_method = Some(clean_label(name)?);
            floor_band = default_floor_band;
        }
        if let Some(name) = &pick.prefill_method {
            prefill_method = Some(clean_label(name)?);
            prefill_band = default_prefill_band;
        }
        if let Some(name) = &pick.kl_method {
            kl_method_label = Some(clean_label(name)?);
            kl_band = default_kl_band;
        }
        if pick.floor_band_pct.is_some() {
            floor_band = validate_pct(pick.floor_band_pct, "floor_band_pct")?;
        }
        if pick.prefill_band_pct.is_some() {
            prefill_band = validate_pct(pick.prefill_band_pct, "prefill_band_pct")?;
        }
        if pick.kl_band.is_some() {
            kl_band = validate_nats(pick.kl_band, "kl_band")?;
        }
        row.floor_method.clone_from(&floor_method);
        row.prefill_method.clone_from(&prefill_method);
        row.kl_method.clone_from(&kl_method_label);
        row.floor_band_pct =
            if pick.legacy { validate_pct(pick.floor_band_pct, "floor_band_pct")? } else { floor_band };
        row.prefill_band_pct =
            if pick.legacy { validate_pct(pick.prefill_band_pct, "prefill_band_pct")? } else { prefill_band };
        row.kl_band = if pick.legacy { validate_nats(pick.kl_band, "kl_band")? } else { kl_band };
        if let Some(link) = &pick.projection {
            let bytes = std::fs::read(within(&root, &link.path)?)?;
            let sum = digest(&bytes);
            ensure!(sum == link.sha256, "stale workload projection");
            let mut estimate: Projection = serde_json::from_slice(&bytes)?;
            ensure!(
                estimate.schema == "sonde-llm/workload-projection/v1"
                    && i > 0
                    && spec.releases[i - 1].sha256.as_ref() == Some(&estimate.baseline_sha256)
                    && pick.sha256.as_ref() == Some(&estimate.candidate_sha256),
                "projection must match both adjacent pinned releases"
            );
            estimate.profile = clean_label(&estimate.profile)?;
            same(&mut projection_profile, estimate.profile.clone(), "workload projection profiles differ")?;
            ensure!(
                estimate.sensitivity_low <= estimate.saved_s_per_request_hour
                    && estimate.saved_s_per_request_hour <= estimate.sensitivity_high,
                "workload projection estimate outside sensitivity range"
            );
            provenance.push(format!("row{}-projection={sum}", i + 1));
            row.projection = Some(estimate);
        }
        if let Some(link) = &pick.score {
            ensure!((1..=i).contains(&link.base), "score base must select an earlier chart row (one-based)");
            let bytes = std::fs::read(within(&root, &link.path)?)?;
            let sum = digest(&bytes);
            ensure!(sum == link.sha256, "stale score sidecar");
            provenance.push(format!("row{}-vs{}-score={sum}", i + 1, link.base));
            let f: ScoreFile = serde_json::from_slice(&bytes)?;
            ensure!(f.schema == "sonde-llm/workload-score/v1", "unexpected score schema");
            ensure!(
                matches!(
                    f.decision.as_str(),
                    "decided" | "not_met" | "covered" | "blocked" | "insufficient" | "not_decidable"
                ),
                "unknown score decision"
            );
            let base = &spec.releases[link.base - 1];
            ensure!(
                !base.legacy
                    && f.inputs.base != f.inputs.candidate
                    && base.sha256.is_some()
                    && pick.sha256.is_some()
                    && base.arms.contains(&f.inputs.base)
                    && pick.arms.contains(&f.inputs.candidate),
                "score arms must match both pinned chart receipts"
            );
            let expected: BTreeSet<_> = link.pairs.iter().flatten().collect();
            let measured: BTreeSet<_> = f.inputs.blocks.iter().map(|b| &b.sha256).collect();
            ensure!(
                !link.pairs.is_empty()
                    && f.inputs.pairs == link.pairs.len()
                    && f.inputs.pairs_used <= f.inputs.pairs as u64
                    && expected.len() == 2 * link.pairs.len()
                    && measured.len() == f.inputs.blocks.len()
                    && expected.iter().all(|h| h
                        .strip_prefix("sha256:")
                        .is_some_and(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())))
                    && measured == expected,
                "score measure-block hashes or pair count differ from the declared pairs"
            );
            same(&mut profile, f.profile.sha256, "workload score profiles differ")?;
            if let Some(s) = f.score
                && let Some(value) = s.covered_saved_s_per_request_hour
            {
                let share = f.coverage.context("score missing coverage")?.share;
                ensure!(
                    (0.0..=1.0).contains(&share) && f.inputs.pairs_used > 0,
                    "invalid score coverage or pair count"
                );
                ensure!(s.lower_bound.zip(s.upper_bound).is_none_or(|(lo, hi)| lo <= hi), "reversed score interval");
                let modeled = f.modeled.map(|m| m.share);
                ensure!(modeled.is_none_or(|share| (0.0..=1.0).contains(&share)), "invalid modeled share");
                row.score = Some(ScorePoint {
                    decision: f.decision,
                    modeled,
                    insufficient: f.insufficient,
                    value,
                    coverage: share,
                    low: s.lower_bound,
                    high: s.upper_bound,
                    speed_only: s.speed_only,
                    pairs: f.inputs.pairs_used,
                    base: link.base - 1,
                });
            }
        }
        rows.push(row);
    }
    let concurrency: BTreeSet<_> = rows.iter().flat_map(|r| r.floor.keys().copied()).collect();
    let peak = concurrency.last().copied().unwrap_or(1);
    let aggregate = spec.aggregate_concurrency.unwrap_or(peak);
    let ttft = spec.ttft_concurrency.unwrap_or(peak);
    ensure!(aggregate > 0 && ttft > 0, "chart concurrency must be positive");
    let panels = plot::panels(&rows, &concurrency, aggregate, ttft);
    if panels.is_empty() {
        bail!("selected measurements contain no chartable values");
    }
    let compact = plot::draw(&title, &rows, &panels, &provenance, false);
    let wide = plot::draw(&title, &rows, &panels, &provenance, true);
    let png = card::rasterize(&wide)?;
    std::fs::create_dir_all(out)?;
    for (name, data) in [
        ("release-history.svg", compact.into_bytes()),
        ("release-history-wide.svg", wide.into_bytes()),
        ("release-history-wide.png", png),
    ] {
        use std::io::Write;
        let mut f = tempfile::NamedTempFile::new_in(out)?;
        f.write_all(&data)?;
        f.persist(out.join(name))?;
    }
    Ok(())
}
