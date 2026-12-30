//! Paired diff between two `kl compare` / `kl score` reports (`sonde-llm/kl-diff/v1`).
//!
//! Separates expected BF16/FP32 prefill rounding noise (`|Δ mean KL| <= noise_nats`) from genuine
//! numerics regressions, with per-category, per-length-bucket, and top-diverging-position breakdowns.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

use super::{Comparison, NEED, same_tier};
use crate::schema::Status;
use crate::session::Tier;

pub const DIFF_SCHEMA: &str = "sonde-llm/kl-diff/v1";
/// Default noise floor (nats) covering typical BF16/FP32 rounding jitter across boots/builds.
pub const DEFAULT_NOISE_NATS: f64 = 0.002;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CategoryDiff {
    pub category: String,
    pub base_positions: usize,
    pub candidate_positions: usize,
    pub base_mean_kl: f64,
    pub candidate_mean_kl: f64,
    pub delta_mean_kl: f64,
    pub base_top1: f64,
    pub candidate_top1: f64,
    pub delta_top1_pp: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BucketDiff {
    pub bucket: String,
    pub base_positions: usize,
    pub candidate_positions: usize,
    pub base_mean_kl: f64,
    pub candidate_mean_kl: f64,
    pub delta_mean_kl: f64,
    pub base_top1: f64,
    pub candidate_top1: f64,
    pub delta_top1_pp: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorstDiff {
    pub item: String,
    pub category: String,
    pub position: usize,
    pub token: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_kl: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_kl: Option<f64>,
    pub delta_kl: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KlDiff {
    pub schema: String,
    pub need: String,
    pub status: Status,
    /// `"within_noise"`, `"improved"`, or `"regressed"`.
    pub verdict: String,
    pub within_noise: bool,
    pub noise_nats: f64,
    pub corpus_sha256: String,
    pub top_logprobs: u32,
    pub reference_model: String,
    pub base_model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_label: Option<String>,
    pub candidate_model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_label: Option<String>,
    pub base_positions: usize,
    pub candidate_positions: usize,
    pub base_mean_kl: f64,
    pub candidate_mean_kl: f64,
    pub delta_mean_kl: f64,
    pub base_p95_kl: f64,
    pub candidate_p95_kl: f64,
    pub delta_p95_kl: f64,
    pub base_max_kl: f64,
    pub candidate_max_kl: f64,
    pub delta_max_kl: f64,
    pub base_top1: f64,
    pub candidate_top1: f64,
    pub delta_top1_pp: f64,
    pub base_top5: f64,
    pub candidate_top5: f64,
    pub delta_top5_pp: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_mean_tv: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_mean_tv: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_tv_pp: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_cvar10_tv: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_cvar10_tv: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_cvar10_tv_pp: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_cvar1_tv: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_cvar1_tv: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_cvar1_tv_pp: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_abs_logprob: Option<f64>,
    pub categories: Vec<CategoryDiff>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub length_buckets: Vec<BucketDiff>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub worst_shifts: Vec<WorstDiff>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_tier: Option<Tier>,
}

/// Compare two `kl compare` / `kl score` reports (`candidate - base`) against `noise_nats`.
pub fn diff_reports(base: &Comparison, cand: &Comparison, noise_nats: f64) -> Result<KlDiff, String> {
    if !noise_nats.is_finite() || noise_nats < 0.0 {
        return Err("--noise-nats must be a finite number >= 0".into());
    }
    let tier = same_tier(base.text_tier, cand.text_tier, "not comparable")?;
    let raw = crate::session::is_raw(tier);
    if base.corpus_sha256 != cand.corpus_sha256 {
        return Err(match raw {
            true => "not comparable: the reports scored two corpora".into(),
            false => format!("not comparable: corpus {} vs {}", base.corpus_sha256, cand.corpus_sha256),
        });
    }
    if base.top_logprobs == 0 || cand.top_logprobs == 0 {
        return Err(format!(
            "not comparable: top_logprobs must be >= 1 (base {}, candidate {})",
            base.top_logprobs, cand.top_logprobs
        ));
    }
    if base.top_logprobs != cand.top_logprobs {
        return Err(format!("not comparable: top_logprobs {} vs {}", base.top_logprobs, cand.top_logprobs));
    }
    if base.positions == 0 || cand.positions == 0 {
        return Err(format!(
            "not comparable: report has zero scored positions (base {}, candidate {})",
            base.positions, cand.positions
        ));
    }
    if base.uncovered > 0 || cand.uncovered > 0 {
        return Err(format!(
            "not comparable: incomplete coverage (uncovered positions: base {}, candidate {})",
            base.uncovered, cand.uncovered
        ));
    }
    if base.positions != cand.positions {
        return Err(format!(
            "not comparable: scored positions differ (base {} vs candidate {})",
            base.positions, cand.positions
        ));
    }
    if !base.mean_kl.is_finite()
        || base.mean_kl < 0.0
        || !cand.mean_kl.is_finite()
        || cand.mean_kl < 0.0
        || !base.top1_agreement.is_finite()
        || !(0.0..=1.0).contains(&base.top1_agreement)
        || !cand.top1_agreement.is_finite()
        || !(0.0..=1.0).contains(&cand.top1_agreement)
    {
        return Err(format!(
            "not comparable: invalid KL or top-1 metrics (base kl={} top1={}, candidate kl={} top1={})",
            base.mean_kl, base.top1_agreement, cand.mean_kl, cand.top1_agreement
        ));
    }
    let bad_rate = |v: Option<f64>| v.is_some_and(|x| !x.is_finite() || !(0.0..=1.0).contains(&x));
    if bad_rate(base.mean_tv)
        || bad_rate(cand.mean_tv)
        || bad_rate(base.cvar10_tv)
        || bad_rate(cand.cvar10_tv)
        || bad_rate(base.cvar1_tv)
        || bad_rate(cand.cvar1_tv)
    {
        return Err("not comparable: TV/CVaR metrics must be finite and within [0, 1]".into());
    }
    if !base.categories.is_empty() || !cand.categories.is_empty() {
        let b_map: BTreeMap<&str, usize> = base.categories.iter().map(|c| (c.category.as_str(), c.positions)).collect();
        let c_map: BTreeMap<&str, usize> = cand.categories.iter().map(|c| (c.category.as_str(), c.positions)).collect();
        if b_map != c_map {
            return Err("not comparable: per-category scored position counts differ between reports".into());
        }
    }
    let mut notes = Vec::new();
    if let (Some(br), Some(cr)) = (&base.reference_record_sha256, &cand.reference_record_sha256)
        && br != cr
    {
        return Err(format!("not comparable: reference distributions differ ({br} vs {cr})"));
    }
    if base.reference_model != cand.reference_model {
        return Err(format!(
            "not comparable: reference models differ ({} vs {})",
            base.reference_model, cand.reference_model
        ));
    }
    match (&base.reference_image_digest, &cand.reference_image_digest) {
        (Some(bd), Some(cd)) if bd != cd => {
            return Err(format!("not comparable: reference image digests differ ({bd} vs {cd})"));
        }
        (Some(_), None) | (None, Some(_))
            if base.reference_record_sha256.is_none() || cand.reference_record_sha256.is_none() =>
        {
            return Err(
                "not comparable: only one report names a reference image digest and no reference_record_sha256 binds them"
                    .into(),
            );
        }
        _ => {}
    }
    if base.reference_label != cand.reference_label {
        notes.push(format!(
            "reference label differs: {} vs {}",
            base.reference_label.as_deref().unwrap_or("-"),
            cand.reference_label.as_deref().unwrap_or("-")
        ));
    }
    if base.reference_record_sha256.is_none() || cand.reference_record_sha256.is_none() {
        notes.push(
            "reference_record_sha256 absent on at least one legacy report; reference distributions not hash-verified"
                .into(),
        );
    }

    let delta_mean_kl = cand.mean_kl - base.mean_kl;
    let delta_p95_kl = cand.p95_kl - base.p95_kl;
    let delta_max_kl = cand.max_kl - base.max_kl;
    let delta_top1_pp = (cand.top1_agreement - base.top1_agreement) * 100.0;
    let delta_top5_pp = (cand.top5_agreement - base.top5_agreement) * 100.0;
    let delta_abs_logprob = match (base.mean_abs_delta_logprob, cand.mean_abs_delta_logprob) {
        (Some(b), Some(c)) => Some(c - b),
        _ => None,
    };

    let within_noise = delta_mean_kl.abs() <= noise_nats;
    let (verdict, status) = if within_noise {
        ("within_noise", Status::Pass)
    } else if delta_mean_kl < -noise_nats {
        ("improved", Status::Pass)
    } else {
        ("regressed", Status::Fail)
    };

    let base_cats: BTreeMap<&str, _> = base.categories.iter().map(|c| (c.category.as_str(), c)).collect();
    let cand_cats: BTreeMap<&str, _> = cand.categories.iter().map(|c| (c.category.as_str(), c)).collect();
    let mut categories = Vec::new();
    for (name, bc) in &base_cats {
        if let Some(cc) = cand_cats.get(name) {
            categories.push(CategoryDiff {
                category: (*name).to_string(),
                base_positions: bc.positions,
                candidate_positions: cc.positions,
                base_mean_kl: bc.mean_kl,
                candidate_mean_kl: cc.mean_kl,
                delta_mean_kl: cc.mean_kl - bc.mean_kl,
                base_top1: bc.top1_agreement,
                candidate_top1: cc.top1_agreement,
                delta_top1_pp: (cc.top1_agreement - bc.top1_agreement) * 100.0,
            });
        }
    }

    let base_buckets: BTreeMap<&str, _> = base.length_buckets.iter().map(|b| (b.bucket.as_str(), b)).collect();
    let cand_buckets: BTreeMap<&str, _> = cand.length_buckets.iter().map(|b| (b.bucket.as_str(), b)).collect();
    let mut length_buckets = Vec::new();
    for b in &base.length_buckets {
        if let Some(cb) = cand_buckets.get(b.bucket.as_str()) {
            length_buckets.push(BucketDiff {
                bucket: b.bucket.clone(),
                base_positions: b.positions,
                candidate_positions: cb.positions,
                base_mean_kl: b.mean_kl,
                candidate_mean_kl: cb.mean_kl,
                delta_mean_kl: cb.mean_kl - b.mean_kl,
                base_top1: b.top1_agreement,
                candidate_top1: cb.top1_agreement,
                delta_top1_pp: (cb.top1_agreement - b.top1_agreement) * 100.0,
            });
        }
    }
    let _ = base_buckets;

    struct WorstEntry {
        category: String,
        token: String,
        base_kl: Option<f64>,
        candidate_kl: Option<f64>,
    }
    let mut worst_map: BTreeMap<(String, usize), WorstEntry> = BTreeMap::new();
    for w in &base.worst {
        worst_map.insert(
            (w.item.clone(), w.position),
            WorstEntry {
                category: w.category.clone(),
                token: w.token.clone(),
                base_kl: Some(w.kl),
                candidate_kl: None,
            },
        );
    }
    for w in &cand.worst {
        worst_map.entry((w.item.clone(), w.position)).and_modify(|e| e.candidate_kl = Some(w.kl)).or_insert_with(
            || WorstEntry {
                category: w.category.clone(),
                token: w.token.clone(),
                base_kl: None,
                candidate_kl: Some(w.kl),
            },
        );
    }
    let mut worst_shifts: Vec<WorstDiff> = worst_map
        .into_iter()
        .map(|((item, position), e)| {
            let delta_kl = e.candidate_kl.unwrap_or(0.0) - e.base_kl.unwrap_or(0.0);
            WorstDiff {
                item,
                category: e.category,
                position,
                token: e.token,
                base_kl: e.base_kl,
                candidate_kl: e.candidate_kl,
                delta_kl,
            }
        })
        .collect();
    worst_shifts.sort_by(|a, b| b.delta_kl.abs().total_cmp(&a.delta_kl.abs()));
    worst_shifts.truncate(5);

    Ok(KlDiff {
        schema: DIFF_SCHEMA.into(),
        need: NEED.into(),
        status,
        verdict: verdict.into(),
        within_noise,
        noise_nats,
        corpus_sha256: base.corpus_sha256.clone(),
        top_logprobs: base.top_logprobs,
        reference_model: base.reference_model.clone(),
        base_model: base.candidate_model.clone(),
        base_label: base.candidate_label.clone(),
        candidate_model: cand.candidate_model.clone(),
        candidate_label: cand.candidate_label.clone(),
        base_positions: base.positions,
        candidate_positions: cand.positions,
        base_mean_kl: base.mean_kl,
        candidate_mean_kl: cand.mean_kl,
        delta_mean_kl,
        base_p95_kl: base.p95_kl,
        candidate_p95_kl: cand.p95_kl,
        delta_p95_kl,
        base_max_kl: base.max_kl,
        candidate_max_kl: cand.max_kl,
        delta_max_kl,
        base_top1: base.top1_agreement,
        candidate_top1: cand.top1_agreement,
        delta_top1_pp,
        base_top5: base.top5_agreement,
        candidate_top5: cand.top5_agreement,
        delta_top5_pp,
        base_mean_tv: base.mean_tv,
        candidate_mean_tv: cand.mean_tv,
        delta_tv_pp: base.mean_tv.zip(cand.mean_tv).map(|(b, c)| (c - b) * 100.0),
        base_cvar10_tv: base.cvar10_tv,
        candidate_cvar10_tv: cand.cvar10_tv,
        delta_cvar10_tv_pp: base.cvar10_tv.zip(cand.cvar10_tv).map(|(b, c)| (c - b) * 100.0),
        base_cvar1_tv: base.cvar1_tv,
        candidate_cvar1_tv: cand.cvar1_tv,
        delta_cvar1_tv_pp: base.cvar1_tv.zip(cand.cvar1_tv).map(|(b, c)| (c - b) * 100.0),
        delta_abs_logprob,
        categories,
        length_buckets,
        worst_shifts,
        notes,
        text_tier: tier,
    })
}

impl KlDiff {
    pub fn terminal(&self) -> String {
        let side = |m: &str, l: &Option<String>| match l {
            Some(l) => format!("{m} ({l})"),
            None => m.to_string(),
        };
        let mut s = String::new();
        let _ = writeln!(
            s,
            "kl diff: {} vs base {} (top-{}, noise ±{:.4} nats)",
            side(&self.candidate_model, &self.candidate_label),
            side(&self.base_model, &self.base_label),
            self.top_logprobs,
            self.noise_nats
        );
        let _ = writeln!(
            s,
            "mean KL: {:.4} -> {:.4} ({:+.4} nats)  p95: {:.4} -> {:.4} ({:+.4})  max: {:.4} -> {:.4} ({:+.4})",
            self.base_mean_kl,
            self.candidate_mean_kl,
            self.delta_mean_kl,
            self.base_p95_kl,
            self.candidate_p95_kl,
            self.delta_p95_kl,
            self.base_max_kl,
            self.candidate_max_kl,
            self.delta_max_kl
        );
        let _ = writeln!(
            s,
            "top-1: {:.2}% -> {:.2}% ({:+.2} pp)  top-5: {:.2}% -> {:.2}% ({:+.2} pp){}",
            self.base_top1 * 100.0,
            self.candidate_top1 * 100.0,
            self.delta_top1_pp,
            self.base_top5 * 100.0,
            self.candidate_top5 * 100.0,
            self.delta_top5_pp,
            self.delta_abs_logprob.map_or(String::new(), |d| format!("  Δ|logprob|: {d:+.4}"))
        );
        if let (Some(bt), Some(ct), Some(dt)) = (self.base_mean_tv, self.candidate_mean_tv, self.delta_tv_pp) {
            let mut tv_line = format!("TV: {:.2}% -> {:.2}% ({dt:+.2} pp)", bt * 100.0, ct * 100.0);
            if let (Some(b10), Some(c10), Some(d10)) =
                (self.base_cvar10_tv, self.candidate_cvar10_tv, self.delta_cvar10_tv_pp)
            {
                let _ = write!(tv_line, "  CVaR10: {:.2}% -> {:.2}% ({d10:+.2} pp)", b10 * 100.0, c10 * 100.0);
            }
            if let (Some(b1), Some(c1), Some(d1)) =
                (self.base_cvar1_tv, self.candidate_cvar1_tv, self.delta_cvar1_tv_pp)
            {
                let _ = write!(tv_line, "  CVaR1: {:.2}% -> {:.2}% ({d1:+.2} pp)", b1 * 100.0, c1 * 100.0);
            }
            let _ = writeln!(s, "{tv_line}");
        }
        if !self.categories.is_empty() {
            let _ = writeln!(s, "categories:");
            for c in &self.categories {
                let _ = writeln!(
                    s,
                    "  {:<11} {:>5} pos  KL {:.4} -> {:.4} ({:+.4})  top-1 {:.2}% -> {:.2}% ({:+.2} pp)",
                    c.category,
                    c.candidate_positions,
                    c.base_mean_kl,
                    c.candidate_mean_kl,
                    c.delta_mean_kl,
                    c.base_top1 * 100.0,
                    c.candidate_top1 * 100.0,
                    c.delta_top1_pp
                );
            }
        }
        if !self.length_buckets.is_empty() {
            let _ = writeln!(s, "length buckets:");
            for b in &self.length_buckets {
                let _ = writeln!(
                    s,
                    "  {:<11} {:>5} pos  KL {:.4} -> {:.4} ({:+.4})  top-1 {:.2}% -> {:.2}% ({:+.2} pp)",
                    b.bucket,
                    b.candidate_positions,
                    b.base_mean_kl,
                    b.candidate_mean_kl,
                    b.delta_mean_kl,
                    b.base_top1 * 100.0,
                    b.candidate_top1 * 100.0,
                    b.delta_top1_pp
                );
            }
        }
        if !self.worst_shifts.is_empty() {
            let _ = writeln!(s, "largest worst-position shifts:");
            for w in &self.worst_shifts {
                let fmt_opt = |v: Option<f64>| v.map_or_else(|| "not in top-5".to_string(), |x| format!("{x:.4}"));
                let _ = writeln!(
                    s,
                    "  {} token {} {:?}: {} -> {} ({:+.4})",
                    w.item,
                    w.position,
                    w.token,
                    fmt_opt(w.base_kl),
                    fmt_opt(w.candidate_kl),
                    w.delta_kl
                );
            }
        }
        for n in &self.notes {
            let _ = writeln!(s, "note: {n}");
        }
        let _ = writeln!(
            s,
            "{}: {} (Δ mean KL {:+.4} vs ±{:.4} nats)",
            self.status, self.verdict, self.delta_mean_kl, self.noise_nats
        );
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kl::{COMPARE_SCHEMA, CategoryStats, LengthBucketStats, Thresholds, Worst};

    fn sample_cmp(label: &str, mean_kl: f64, code_kl: f64, long_kl: f64) -> Comparison {
        Comparison {
            schema: COMPARE_SCHEMA.into(),
            need: NEED.into(),
            status: Status::Pass,
            reference_model: "ref-model".into(),
            reference_label: Some("ref".into()),
            candidate_model: "cand-model".into(),
            candidate_label: Some(label.into()),
            reference_image_digest: None,
            reference_record_sha256: Some("sha256:ref-dist-1".into()),
            candidate_image_digest: None,
            reference_producer: None,
            candidate_producer: None,
            corpus_sha256: "sha256:abc".into(),
            methods: ["prompt_logprobs".into(), "prompt_logprobs".into()],
            top_logprobs: 20,
            matched_by: "token_id".into(),
            positions: 1648,
            uncovered: 0,
            mean_kl,
            p95_kl: mean_kl * 3.5,
            max_kl: 1.5,
            mean_tv: None,
            mean_tv_upper: None,
            cvar10_tv: None,
            cvar10_tv_upper: None,
            cvar1_tv: None,
            cvar1_tv_upper: None,
            answer_nats: None,
            mean_retained_mass: None,
            mean_tv_tail_bound: None,
            top1_agreement: 0.955,
            top5_agreement: 0.90,
            high_conf_positions: None,
            high_conf_flips: None,
            high_conf_flip_rate: None,
            margin_conf_positions: None,
            margin_conf_flips: None,
            margin_conf_flip_rate: None,
            scored_items: None,
            greedy_preserved_items: None,
            confidence_assessed_items: None,
            confidence_preserved_items: None,
            bootstrap_se: None,
            reference_ppl: None,
            candidate_ppl: None,
            delta_ppl_pct: None,
            mean_abs_delta_logprob: Some(0.11),
            delta_positions: 1648,
            categories: vec![CategoryStats {
                category: "code".into(),
                positions: 551,
                mean_kl: code_kl,
                top1_agreement: 0.98,
                mean_tv: None,
                cvar10_tv: None,
                cvar1_tv: None,
                high_conf_positions: None,
                high_conf_flips: None,
                margin_conf_positions: None,
                margin_conf_flips: None,
            }],
            length_buckets: vec![
                LengthBucketStats { bucket: "<128 tok".into(), positions: 400, mean_kl: 0.020, top1_agreement: 0.96 },
                LengthBucketStats {
                    bucket: ">=128 tok".into(),
                    positions: 1248,
                    mean_kl: long_kl,
                    top1_agreement: 0.95,
                },
            ],
            position_buckets: Vec::new(),
            hesitation: None,
            worst: vec![Worst {
                item: "prose-story".into(),
                category: "prose".into(),
                position: 4,
                kl: 1.5 + mean_kl * 10.0,
                token: " kept".into(),
                context: None,
                reference_top: Vec::new(),
                candidate_top: Vec::new(),
            }],
            thresholds: Thresholds::default(),
            breaches: Vec::new(),
            notes: Vec::new(),
            text_tier: None,
        }
    }

    #[test]
    fn diff_classifies_noise_regression_and_improvement() {
        let base = sample_cmp("wave3d", 0.0226, 0.0105, 0.0230);
        let noise_cand = sample_cmp("wave4b", 0.0241, 0.0138, 0.0242);
        let d_noise = diff_reports(&base, &noise_cand, 0.002).unwrap();
        assert_eq!(d_noise.status, Status::Pass);
        assert_eq!(d_noise.verdict, "within_noise");
        assert!(d_noise.within_noise);
        assert_eq!(d_noise.length_buckets.len(), 2);

        let reg_cand = sample_cmp("wave4a", 0.0276, 0.0160, 0.0295);
        let d_reg = diff_reports(&base, &reg_cand, 0.002).unwrap();
        assert_eq!(d_reg.status, Status::Fail);
        assert_eq!(d_reg.verdict, "regressed");
        assert!(!d_reg.within_noise);
        assert!(d_reg.terminal().contains("FAIL: regressed"));
        assert!(d_reg.terminal().contains(">=128 tok"));

        let d_imp = diff_reports(&reg_cand, &base, 0.002).unwrap();
        assert_eq!(d_imp.status, Status::Pass);
        assert_eq!(d_imp.verdict, "improved");

        let mut other_corpus = noise_cand.clone();
        other_corpus.corpus_sha256 = "sha256:different".into();
        assert!(diff_reports(&base, &other_corpus, 0.002).is_err());

        // Candidate omitting hard positions (fewer positions or uncovered > 0) must be refused, never "improved".
        let mut omitted = sample_cmp("omitted", 0.0, 0.0, 0.0);
        omitted.positions = base.positions - 1;
        omitted.uncovered = 1;
        omitted.status = Status::Warn;
        let err = diff_reports(&base, &omitted, 0.002).unwrap_err();
        assert!(err.contains("uncovered"), "{err}");

        let mut fewer_pos = sample_cmp("fewer", 0.0, 0.0, 0.0);
        fewer_pos.positions = base.positions - 1;
        let err = diff_reports(&base, &fewer_pos, 0.002).unwrap_err();
        assert!(err.contains("scored positions differ"), "{err}");

        let mut zero_k = sample_cmp("zero-k", 0.0, 0.0, 0.0);
        zero_k.top_logprobs = 0;
        let err = diff_reports(&base, &zero_k, 0.002).unwrap_err();
        assert!(err.contains("top_logprobs must be >= 1"), "{err}");

        let mut zero_pos = sample_cmp("zero-pos", 0.0, 0.0, 0.0);
        zero_pos.positions = 0;
        let err = diff_reports(&base, &zero_pos, 0.002).unwrap_err();
        assert!(err.contains("zero scored positions"), "{err}");

        // Equal total positions but different per-category position counts (e.g. different partial subsets) must fail.
        let mut skewed_cats = sample_cmp("skewed", 0.02, 0.01, 0.02);
        skewed_cats.categories[0].positions -= 10;
        let err = diff_reports(&base, &skewed_cats, 0.002).unwrap_err();
        assert!(err.contains("per-category scored position counts differ"), "{err}");

        // Negative mean_kl must fail.
        let neg = sample_cmp("neg", -0.01, 0.01, 0.02);
        let err = diff_reports(&base, &neg, 0.002).unwrap_err();
        assert!(err.contains("invalid KL"), "{err}");

        // TV/CVaR deltas propagate and format when present on both reports, and invalid TV is rejected.
        let mut tv_base = base.clone();
        tv_base.mean_tv = Some(0.03);
        tv_base.cvar10_tv = Some(0.12);
        tv_base.cvar1_tv = Some(0.28);
        let mut tv_cand = noise_cand.clone();
        tv_cand.mean_tv = Some(0.04);
        tv_cand.cvar10_tv = Some(0.15);
        tv_cand.cvar1_tv = Some(0.35);
        let d_tv = diff_reports(&tv_base, &tv_cand, 0.002).unwrap();
        assert!((d_tv.delta_tv_pp.unwrap() - 1.0).abs() < 1e-9);
        assert!((d_tv.delta_cvar1_tv_pp.unwrap() - 7.0).abs() < 1e-9);
        assert!(d_tv.terminal().contains("TV: 3.00% -> 4.00% (+1.00 pp)"), "{}", d_tv.terminal());

        tv_cand.mean_tv = Some(1.5);
        assert!(diff_reports(&tv_base, &tv_cand, 0.002).unwrap_err().contains("TV/CVaR"));

        // Different reference distributions, reference model, or reference image digest must all be refused.
        let mut diff_ref_dist = noise_cand.clone();
        diff_ref_dist.reference_record_sha256 = Some("sha256:ref-dist-2".into());
        assert!(diff_reports(&base, &diff_ref_dist, 0.002).unwrap_err().contains("reference distributions differ"));

        let mut diff_ref_model = noise_cand.clone();
        diff_ref_model.reference_model = "other-ref".into();
        assert!(diff_reports(&base, &diff_ref_model, 0.002).unwrap_err().contains("reference models differ"));

        let mut ref_img_a = base.clone();
        ref_img_a.reference_image_digest = Some("sha256:rev1".into());
        let mut ref_img_b = noise_cand.clone();
        ref_img_b.reference_image_digest = Some("sha256:rev2".into());
        assert!(diff_reports(&ref_img_a, &ref_img_b, 0.002).unwrap_err().contains("reference image digests differ"));
    }
}
