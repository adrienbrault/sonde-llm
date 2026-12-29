//! `sonde-llm kl select`: signal-informed KL corpus pruning and G-theory reliability study.
//!
//! Given a reference `kl record` and two or more candidate `kl record`s on the same corpus (e.g. FP8, FitQ, MXFP4,
//! or proxy quant checkpoints), computes the per-item forward KL matrix (`arms × items`), runs a two-way crossed
//! random-effects Generalizability Theory (G-theory) variance decomposition, and greedily selects a compact subset
//! of high-signal items that preserves arm ranking and relative reliability ($G$) at a fraction of the token cost
//! (Hardy, Reuel et al., "Benchmarks as Measurement Instruments", arXiv:2612.12308).
//!
//! When `--corpus <sampled.json[.gz]>` and `--corpus-out <out.json[.gz]>` are provided, writes a SHA-verified pruned
//! `SampledCorpus` containing only the selected items, ready for fast `kl record --corpus` / `kl score --corpus`
//! inner-loop fidelity screening.

use std::collections::BTreeSet;
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

use super::sampled::SampledCorpus;
use super::{Item, MIN_TOP_LOGPROBS, Record, position_kl, same_tier};
use crate::http::round3;
use crate::schema::ToolInfo;
use crate::session::Tier;
use crate::stats::gtheory::{GStudy, select_items};

pub const SELECT_SCHEMA: &str = "sonde-llm/kl-select/v1";

/// Signal-to-noise and selection status for one corpus item.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SelectedItemInfo {
    pub id: String,
    pub category: String,
    pub positions: usize,
    pub mean_kl_across_arms: f64,
    pub signal_loading: f64,
    pub residual_sd: f64,
    pub snr: f64,
    pub selected: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rank: Option<usize>,
}

/// Summary of one candidate arm on the full corpus vs the selected subset.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArmComparison {
    pub arm: String,
    pub full_mean_kl: f64,
    pub selected_mean_kl: f64,
}

/// Output of `sonde-llm kl select` (`sonde-llm/kl-select/v1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SelectReport {
    pub schema: String,
    pub tool: ToolInfo,
    pub corpus_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_tier: Option<Tier>,
    pub top_logprobs: u32,
    pub stratified: bool,
    pub total_items: usize,
    pub selected_items: usize,
    pub total_positions: usize,
    pub selected_positions: usize,
    pub item_cost_pct: f64,
    pub position_cost_pct: f64,
    pub full: GStudy,
    pub selected: GStudy,
    pub random_g_at_k: f64,
    pub random_phi_at_k: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arm_mean_corr: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub in_sample_warning: Option<String>,
    pub selected_ids: Vec<String>,
    pub arms: Vec<ArmComparison>,
    pub items: Vec<SelectedItemInfo>,
}

fn round6(x: f64) -> f64 {
    (x * 1e6).round() / 1e6
}

fn arm_label(record: &Record, fallback: &str) -> String {
    record
        .producer
        .as_ref()
        .and_then(|p| p.checkpoint.clone())
        .or_else(|| record.label.clone())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| fallback.to_string())
}

fn item_mean_kl(ri: &Item, ci: &Item, k: usize) -> Result<(f64, usize), String> {
    if ri.id != ci.id {
        return Err(format!("item mismatch: reference has {:?}, candidate has {:?}", ri.id, ci.id));
    }
    if ri.positions.len() != ci.positions.len() {
        return Err(format!(
            "item {}: token count differs ({} vs {}); tokenization must match",
            ri.id,
            ri.positions.len(),
            ci.positions.len()
        ));
    }
    let mut sum = 0.0_f64;
    let mut scored = 0usize;
    for (a, b) in ri.positions.iter().zip(&ci.positions) {
        if a.top.is_empty() || b.top.is_empty() {
            continue;
        }
        if let Some(d) = position_kl(&a.top, &b.top, k) {
            sum += d;
            scored += 1;
        }
    }
    if scored == 0 {
        return Err(format!("item {}: no scored positions with top-k logprobs on both sides", ri.id));
    }
    Ok((sum / scored as f64, scored))
}

/// Run G-theory variance decomposition and signal-informed item selection over a reference `Record` and `>= 2`
/// candidate `Record`s scored on the same corpus.
pub fn select_from_records(
    reference: &Record,
    candidates: &[(String, Record)],
    top: Option<usize>,
    fraction: Option<f64>,
    stratified: bool,
) -> Result<SelectReport, String> {
    if candidates.len() < 2 {
        return Err("kl select needs at least two candidate records to estimate arm signal vs noise".into());
    }
    let n = reference.items.len();
    if n < 2 {
        return Err(format!("kl select needs a corpus with at least 2 items (reference has {n})"));
    }

    let k = candidates.iter().map(|(_, c)| c.top_logprobs).fold(reference.top_logprobs, u32::min);
    if k < MIN_TOP_LOGPROBS {
        return Err(format!("kl select needs top_logprobs >= {MIN_TOP_LOGPROBS} (got {k})"));
    }

    let mut tier = reference.text_tier;
    for (name, cand) in candidates {
        tier = same_tier(tier, cand.text_tier, name)?;
        if cand.corpus_sha256 != reference.corpus_sha256 {
            return Err(format!(
                "{name}: corpus {} does not match reference {}",
                cand.corpus_sha256, reference.corpus_sha256
            ));
        }
        if cand.items.len() != n {
            return Err(format!("{name}: item count {} differs from reference {n}", cand.items.len()));
        }
    }

    let target_k = match (top, fraction) {
        (Some(t), _) => {
            if t < 2 {
                return Err("--top must be at least 2".into());
            }
            t.min(n)
        }
        (None, Some(f)) => {
            if !(f.is_finite() && f > 0.0 && f <= 1.0) {
                return Err(format!("--fraction must be in (0, 1], got {f}"));
            }
            ((n as f64) * f).round().max(2.0).min(n as f64) as usize
        }
        (None, None) => ((n as f64) * 0.25).round().max(2.0).min(n as f64) as usize,
    };

    // Build `arms × items` mean-KL matrix and record scored position counts per item.
    let mut matrix: Vec<Vec<f64>> = Vec::with_capacity(candidates.len());
    let mut item_positions = vec![0usize; n];
    let mut arm_names: Vec<String> = Vec::with_capacity(candidates.len());

    for (fallback, cand) in candidates {
        arm_names.push(arm_label(cand, fallback));
        let mut row = Vec::with_capacity(n);
        for (idx, (ri, ci)) in reference.items.iter().zip(&cand.items).enumerate() {
            let (kl, scored) = item_mean_kl(ri, ci, k as usize).map_err(|e| format!("{fallback}: {e}"))?;
            row.push(kl);
            item_positions[idx] = item_positions[idx].max(scored);
        }
        matrix.push(row);
    }

    let cats: Vec<&str> = reference.items.iter().map(|it| it.category.as_str()).collect();
    let sel = select_items(&matrix, target_k, Some(&cats), stratified)
        .ok_or_else(|| "could not compute G-theory reliability study on KL matrix".to_string())?;

    let selected_set: BTreeSet<usize> = sel.selected_indices.iter().copied().collect();
    let total_positions: usize = item_positions.iter().sum();
    let selected_positions: usize = selected_set.iter().map(|&i| item_positions[i]).sum();
    let item_cost_pct = round3(selected_set.len() as f64 * 100.0 / n as f64);
    let position_cost_pct =
        if total_positions > 0 { round3(selected_positions as f64 * 100.0 / total_positions as f64) } else { 0.0 };

    // Keep selected IDs in selection rank order.
    let selected_ids: Vec<String> = sel.selected_indices.iter().map(|&i| reference.items[i].id.clone()).collect();

    let arms: Vec<ArmComparison> = arm_names
        .into_iter()
        .enumerate()
        .map(|(a, arm)| {
            let full_mean = matrix[a].iter().sum::<f64>() / n as f64;
            let sel_mean =
                sel.selected_indices.iter().map(|&i| matrix[a][i]).sum::<f64>() / sel.selected_indices.len() as f64;
            ArmComparison { arm, full_mean_kl: round6(full_mean), selected_mean_kl: round6(sel_mean) }
        })
        .collect();

    let mut items: Vec<SelectedItemInfo> = sel
        .item_scores
        .iter()
        .map(|s| {
            let i = s.index;
            let mean_kl = matrix.iter().map(|r| r[i]).sum::<f64>() / matrix.len() as f64;
            SelectedItemInfo {
                id: reference.items[i].id.clone(),
                category: reference.items[i].category.clone(),
                positions: item_positions[i],
                mean_kl_across_arms: round6(mean_kl),
                signal_loading: s.signal_loading,
                residual_sd: s.residual_sd,
                snr: s.snr,
                selected: s.selected,
                rank: s.rank,
            }
        })
        .collect();
    // Present selected items first (in rank order), then unselected items by SNR descending.
    items.sort_by(|a, b| match (a.rank, b.rank) {
        (Some(ra), Some(rb)) => ra.cmp(&rb),
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => b.snr.total_cmp(&a.snr).then_with(|| a.id.cmp(&b.id)),
    });

    Ok(SelectReport {
        schema: SELECT_SCHEMA.into(),
        tool: ToolInfo::default(),
        corpus_sha256: reference.corpus_sha256.clone(),
        text_tier: tier,
        top_logprobs: k,
        stratified,
        total_items: n,
        selected_items: selected_set.len(),
        total_positions,
        selected_positions,
        item_cost_pct,
        position_cost_pct,
        full: sel.full,
        selected: sel.selected,
        random_g_at_k: sel.random_g_at_k,
        random_phi_at_k: sel.random_phi_at_k,
        arm_mean_corr: sel.arm_mean_corr,
        in_sample_warning: sel.in_sample_warning,
        selected_ids,
        arms,
        items,
    })
}

/// Prune a [`SampledCorpus`] down to `selected_ids`, preserving original item order and recomputing `corpus_sha256`.
pub fn prune_corpus(corpus: &SampledCorpus, selected_ids: &[String]) -> Result<SampledCorpus, String> {
    let keep: BTreeSet<&str> = selected_ids.iter().map(String::as_str).collect();
    let items: Vec<_> = corpus.items.iter().filter(|it| keep.contains(it.id.as_str())).cloned().collect();
    if items.len() != keep.len() {
        let present: BTreeSet<&str> = items.iter().map(|it| it.id.as_str()).collect();
        let missing: Vec<&str> = keep.difference(&present).copied().collect();
        return Err(format!("corpus is missing selected item(s): {}", missing.join(", ")));
    }
    let mut pruned = corpus.clone();
    pruned.items = items;
    pruned.corpus_sha256 = pruned.expected_sha256();
    Ok(pruned)
}

impl SelectReport {
    pub fn markdown(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "### KL Signal-Informed Selection ({}/{} items, {:.1}% items / {:.1}% tokens, {} arms)\n",
            self.selected_items,
            self.total_items,
            self.item_cost_pct,
            self.position_cost_pct,
            self.arms.len()
        );
        let _ = writeln!(out, "- **Full corpus ({} items):** {}", self.total_items, self.full.summary());
        let _ = writeln!(
            out,
            "- **Selected subset ({} items):** {} (vs random k={}: G={:.3}, Φ={:.3})",
            self.selected_items,
            self.selected.summary(),
            self.selected_items,
            self.random_g_at_k,
            self.random_phi_at_k
        );
        if let Some(r) = self.arm_mean_corr {
            let _ = writeln!(out, "- **Arm-mean correlation (selected vs full):** r = {r:.3}");
        }
        if let Some(ref w) = self.in_sample_warning {
            let _ = writeln!(out, "- **Note:** {w}");
        }
        let _ = writeln!(out, "\n| Arm | Full mean KL | Selected mean KL |");
        let _ = writeln!(out, "|---|---:|---:|");
        for a in &self.arms {
            let _ =
                writeln!(out, "| {} | {:.5} | {:.5} |", a.arm.replace('|', "\\|"), a.full_mean_kl, a.selected_mean_kl);
        }
        let _ = writeln!(out, "\n| Rank | Keep | Item | Category | Positions | Mean KL | Loading β | Res SD | SNR |");
        let _ = writeln!(out, "|---:|:---:|---|---|---:|---:|---:|---:|---:|");
        for it in &self.items {
            let rank = it.rank.map_or_else(|| "—".into(), |r| r.to_string());
            let keep = if it.selected { "yes" } else { "" };
            let _ = writeln!(
                out,
                "| {rank} | {keep} | `{}` | {} | {} | {:.5} | {:+.3} | {:.5} | {:.1} |",
                it.id.replace('|', "\\|"),
                it.category.replace('|', "\\|"),
                it.positions,
                it.mean_kl_across_arms,
                it.signal_loading,
                it.residual_sd,
                it.snr
            );
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kl::{Alt, PROMPT_LOGPROBS, Position, SCHEMA};

    fn pos_from_p(p0: f64) -> Position {
        let p0 = p0.clamp(1e-6, 1.0 - 1e-6);
        let p1 = 1.0 - p0;
        Position {
            id: Some(1),
            text: Some("a".into()),
            logprob: Some(p0.ln()),
            top: vec![
                Alt { id: Some(1), text: Some("a".into()), logprob: p0.ln() },
                Alt { id: Some(2), text: Some("b".into()), logprob: p1.ln() },
                Alt { id: Some(3), text: Some("c".into()), logprob: (-20.0_f64) },
                Alt { id: Some(4), text: Some("d".into()), logprob: (-21.0_f64) },
                Alt { id: Some(5), text: Some("e".into()), logprob: (-22.0_f64) },
            ],
        }
    }

    fn make_record(label: &str, item_probs: &[(&str, &str, f64)]) -> Record {
        let items: Vec<Item> = item_probs
            .iter()
            .map(|(id, cat, p)| Item { id: (*id).into(), category: (*cat).into(), positions: vec![pos_from_p(*p); 4] })
            .collect();
        Record {
            schema: SCHEMA.into(),
            tool: ToolInfo::default(),
            created_utc: "2026-01-01T00:00:00Z".into(),
            model: "demo".into(),
            label: Some(label.into()),
            image_digest: None,
            method: PROMPT_LOGPROBS.into(),
            corpus_sha256: "sha256:abc".into(),
            top_logprobs: 5,
            items,
            producer: None,
            text_tier: None,
            unknown_fields: Vec::new(),
        }
    }

    #[test]
    fn kl_select_picks_high_signal_items_over_noisy_distractors() {
        // Reference has p0 = 0.90 on all 10 items.
        // Items s0, s1, s2 monotonically reflect arm degradation (arm0=0.88, arm1=0.75, arm2=0.55).
        // Items n0..n6 are noisy distractors whose shift flips erratically across arms.
        let ref_spec: Vec<(&str, &str, f64)> = vec![
            ("s0", "code", 0.90),
            ("s1", "math", 0.90),
            ("s2", "tools", 0.90),
            ("n0", "prose", 0.90),
            ("n1", "prose", 0.90),
            ("n2", "code", 0.90),
            ("n3", "math", 0.90),
            ("n4", "tools", 0.90),
            ("n5", "prose", 0.90),
            ("n6", "prose", 0.90),
        ];
        let reference = make_record("ref", &ref_spec);

        let arm0 = make_record(
            "fp8",
            &[
                ("s0", "code", 0.88),
                ("s1", "math", 0.87),
                ("s2", "tools", 0.86),
                ("n0", "prose", 0.55),
                ("n1", "prose", 0.89),
                ("n2", "code", 0.60),
                ("n3", "math", 0.88),
                ("n4", "tools", 0.65),
                ("n5", "prose", 0.87),
                ("n6", "prose", 0.58),
            ],
        );
        let arm1 = make_record(
            "fitq",
            &[
                ("s0", "code", 0.75),
                ("s1", "math", 0.74),
                ("s2", "tools", 0.72),
                ("n0", "prose", 0.88),
                ("n1", "prose", 0.60),
                ("n2", "code", 0.85),
                ("n3", "math", 0.58),
                ("n4", "tools", 0.86),
                ("n5", "prose", 0.62),
                ("n6", "prose", 0.84),
            ],
        );
        let arm2 = make_record(
            "int4",
            &[
                ("s0", "code", 0.50),
                ("s1", "math", 0.48),
                ("s2", "tools", 0.45),
                ("n0", "prose", 0.75),
                ("n1", "prose", 0.80),
                ("n2", "code", 0.72),
                ("n3", "math", 0.78),
                ("n4", "tools", 0.70),
                ("n5", "prose", 0.82),
                ("n6", "prose", 0.76),
            ],
        );

        let rep = select_from_records(
            &reference,
            &[("a0".into(), arm0), ("a1".into(), arm1), ("a2".into(), arm2)],
            Some(3),
            None,
            false,
        )
        .unwrap();
        assert_eq!(rep.selected_items, 3);
        assert_eq!(rep.item_cost_pct, 30.0);
        let mut chosen = rep.selected_ids.clone();
        chosen.sort();
        assert_eq!(chosen, vec!["s0", "s1", "s2"], "{rep:?}");
        assert!(rep.selected.g_relative > rep.random_g_at_k, "{rep:?}");
        assert!(rep.selected.g_relative > 0.95, "{rep:?}");
        let md = rep.markdown();
        assert!(md.contains("KL Signal-Informed Selection") && md.contains("Selected subset"), "{md}");
    }
}
