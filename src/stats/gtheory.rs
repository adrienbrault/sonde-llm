//! Generalizability Theory (G-theory) reliability decomposition and signal-informed item selection.
//!
//! Treats a multi-arm × multi-item benchmark matrix as a measurement instrument (Brennan 2001; Hardy, Reuel et al.,
//! "Benchmarks as Measurement Instruments", arXiv:2612.12308). Decomposes observed variance into true arm signal
//! (`var_arm`), shared item difficulty (`var_item`), and arm×item residual noise (`var_residual`) via a two-way
//! crossed random-effects ANOVA, reporting:
//! - `g_relative` ($G$): relative reliability for ranking arms on a shared item set (item variance cancels).
//! - `phi_absolute` ($\Phi$): absolute dependability for generalizing absolute scores to new items.
//! - `items_for_g90`: D-study item count required to reach $G \ge 0.90$.
//! - [`select_items`]: greedy forward signal-informed item selector that preserves arm ranking and relative
//!   reliability at a fraction of the evaluation cost.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::http::round3;

/// Standard reliability bar used in psychometrics and benchmark reliability studies ($G \ge 0.90$).
pub const RELIABLE_G: f64 = 0.90;

/// Two-way crossed random-effects G-study over an `arms × items` matrix.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GStudy {
    pub arms: usize,
    pub items: usize,
    pub var_arm: f64,
    pub var_item: f64,
    pub var_residual: f64,
    pub arm_share_pct: f64,
    pub item_share_pct: f64,
    pub residual_share_pct: f64,
    /// Relative generalizability coefficient $G(n) \in [0, 1]$ for ranking arms across the shared item set.
    pub g_relative: f64,
    /// Absolute dependability coefficient $\Phi(n) \in [0, 1]$ for predicting absolute performance on unseen items.
    pub phi_absolute: f64,
    /// `true` when `g_relative >= RELIABLE_G` (0.90).
    pub reliable: bool,
    /// Minimum item count projected by the D-study to achieve $G \ge 0.90$ (`None` when `var_arm == 0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub items_for_g90: Option<usize>,
}

impl GStudy {
    /// One-line human-readable diagnostic summary.
    pub fn summary(&self) -> String {
        let status = if self.reliable { "reliable >=0.90" } else { "below 0.90 — noisy ranking" };
        let need = match self.items_for_g90 {
            Some(n) => format!(", n(G>=0.90)={n}"),
            None => ", n(G>=0.90)=∞ (no arm signal)".into(),
        };
        format!(
            "G={:.3} ({status}), Φ={:.3}{need}, var: arm {:.1}% / item {:.1}% / res {:.1}%",
            self.g_relative, self.phi_absolute, self.arm_share_pct, self.item_share_pct, self.residual_share_pct
        )
    }
}

fn round6(x: f64) -> f64 {
    (x * 1e6).round() / 1e6
}

/// D-study projection: expected relative reliability $G(k)$ for a random sample of `k` items from this universe.
pub fn g_at_n(study: &GStudy, k: usize) -> f64 {
    let k = k.max(1) as f64;
    let err = study.var_residual / k;
    let denom = study.var_arm + err;
    if denom <= 0.0 { 0.0 } else { (study.var_arm / denom).clamp(0.0, 1.0) }
}

/// D-study projection: expected absolute dependability $\Phi(k)$ for a random sample of `k` items.
pub fn phi_at_n(study: &GStudy, k: usize) -> f64 {
    let k = k.max(1) as f64;
    let err = (study.var_item + study.var_residual) / k;
    let denom = study.var_arm + err;
    if denom <= 0.0 { 0.0 } else { (study.var_arm / denom).clamp(0.0, 1.0) }
}

/// Compute a two-way crossed random-effects G-study over `matrix[arm][item]`.
/// Returns `None` when fewer than 2 arms or 2 items exist, rows differ in length, or any value is non-finite.
pub fn g_study(matrix: &[Vec<f64>]) -> Option<GStudy> {
    let m = matrix.len();
    if m < 2 {
        return None;
    }
    let n = matrix[0].len();
    if n < 2 || matrix.iter().any(|r| r.len() != n || r.iter().any(|v| !v.is_finite())) {
        return None;
    }
    let mf = m as f64;
    let nf = n as f64;

    let mut arm_means = vec![0.0_f64; m];
    let mut item_means = vec![0.0_f64; n];
    let mut grand = 0.0_f64;
    for (a, row) in matrix.iter().enumerate() {
        let mut s = 0.0;
        for (i, &v) in row.iter().enumerate() {
            s += v;
            item_means[i] += v;
        }
        arm_means[a] = s / nf;
        grand += s;
    }
    grand /= mf * nf;
    for im in &mut item_means {
        *im /= mf;
    }

    let ss_arm: f64 = nf * arm_means.iter().map(|&am| (am - grand).powi(2)).sum::<f64>();
    let ss_item: f64 = mf * item_means.iter().map(|&im| (im - grand).powi(2)).sum::<f64>();
    let mut ss_res = 0.0_f64;
    for (a, row) in matrix.iter().enumerate() {
        for (i, &v) in row.iter().enumerate() {
            let e = v - arm_means[a] - item_means[i] + grand;
            ss_res += e * e;
        }
    }

    let ms_arm = ss_arm / (mf - 1.0);
    let ms_item = ss_item / (nf - 1.0);
    let ms_res = ss_res / ((mf - 1.0) * (nf - 1.0));

    let var_arm = ((ms_arm - ms_res) / nf).max(0.0);
    let var_item = ((ms_item - ms_res) / mf).max(0.0);
    let var_residual = ms_res.max(0.0);

    let total = var_arm + var_item + var_residual;
    let share = |v: f64| if total > 0.0 { round3(v * 100.0 / total) } else { 0.0 };

    let g_denom = var_arm + var_residual / nf;
    let g_relative = if g_denom <= 0.0 { 0.0 } else { (var_arm / g_denom).clamp(0.0, 1.0) };
    let phi_denom = var_arm + (var_item + var_residual) / nf;
    let phi_absolute = if phi_denom <= 0.0 { 0.0 } else { (var_arm / phi_denom).clamp(0.0, 1.0) };
    let items_for_g90 = if var_arm > 0.0 {
        let ratio = (RELIABLE_G / (1.0 - RELIABLE_G)) * (var_residual / var_arm);
        let needed = ratio.ceil().max(1.0);
        if needed.is_finite() && needed <= (usize::MAX / 2) as f64 { Some(needed as usize) } else { None }
    } else {
        None
    };

    Some(GStudy {
        arms: m,
        items: n,
        var_arm,
        var_item,
        var_residual,
        arm_share_pct: share(var_arm),
        item_share_pct: share(var_item),
        residual_share_pct: share(var_residual),
        g_relative: round3(g_relative),
        phi_absolute: round3(phi_absolute),
        reliable: g_relative >= RELIABLE_G,
        items_for_g90,
    })
}

/// Exact Pearson correlation coefficient between two equal-length finite slices; `None` when variance is zero.
pub fn pearson(a: &[f64], b: &[f64]) -> Option<f64> {
    if a.len() != b.len() || a.len() < 2 {
        return None;
    }
    let n = a.len() as f64;
    let ma = a.iter().sum::<f64>() / n;
    let mb = b.iter().sum::<f64>() / n;
    let (mut cov, mut va, mut vb) = (0.0, 0.0, 0.0);
    for (&x, &y) in a.iter().zip(b) {
        if !(x.is_finite() && y.is_finite()) {
            return None;
        }
        let dx = x - ma;
        let dy = y - mb;
        cov += dx * dy;
        va += dx * dx;
        vb += dy * dy;
    }
    let denom = (va * vb).sqrt();
    (denom > 0.0).then(|| (cov / denom).clamp(-1.0, 1.0))
}

/// Signal-to-noise statistics for a single benchmark item computed against leave-one-item-out arm means.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ItemScore {
    pub index: usize,
    /// Leave-one-item-out regression slope onto arm signal (positive = aligns with true arm ordering).
    pub signal_loading: f64,
    /// Residual standard deviation of this item around the linear arm-signal fit (lower = cleaner).
    pub residual_sd: f64,
    /// Signal-to-noise ratio (`signal_loading / residual_sd`, capped when residual is zero).
    pub snr: f64,
    pub selected: bool,
    /// 1-based greedy selection order when `selected` is `true`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rank: Option<usize>,
}

/// Output of [`select_items`]: full vs selected reliability, random-subset baseline at `k`, and per-item diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SelectionResult {
    pub full: GStudy,
    pub selected: GStudy,
    /// Expected relative reliability $G(k)$ of a uniformly random subset of size `k`.
    pub random_g_at_k: f64,
    /// Expected absolute dependability $\Phi(k)$ of a uniformly random subset of size `k`.
    pub random_phi_at_k: f64,
    /// Pearson correlation between arm means on the selected subset and arm means on the full item set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arm_mean_corr: Option<f64>,
    /// Advisory warning when few arms (`m < 5`) make greedy in-sample reliability estimates prone to overfitting.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub in_sample_warning: Option<String>,
    /// Selected item indices in greedy selection order.
    pub selected_indices: Vec<usize>,
    /// Signal-to-noise score for every item `0..n`.
    pub item_scores: Vec<ItemScore>,
}

fn submatrix(matrix: &[Vec<f64>], cols: &[usize]) -> Vec<Vec<f64>> {
    matrix.iter().map(|row| cols.iter().map(|&c| row[c]).collect()).collect()
}

fn arm_means_of(matrix: &[Vec<f64>], cols: &[usize]) -> Vec<f64> {
    let k = cols.len().max(1) as f64;
    matrix.iter().map(|row| cols.iter().map(|&c| row[c]).sum::<f64>() / k).collect()
}

/// Signal-informed greedy forward item selection for the many-item, few-arm regime.
///
/// Scores every item by leave-one-item-out signal loading and residual error, then greedily grows a subset of size `k`
/// (clamped to `[2, n]`) maximizing relative generalizability $G(S)$ weighted by alignment with full-benchmark arm
/// ordering. When `stratified` is `true` and `categories` is provided, covers every distinct category with its
/// highest-signal item before filling remaining slots globally.
pub fn select_items(
    matrix: &[Vec<f64>],
    k: usize,
    categories: Option<&[&str]>,
    stratified: bool,
) -> Option<SelectionResult> {
    let full = g_study(matrix)?;
    let m = matrix.len();
    let n = matrix[0].len();
    if let Some(cats) = categories
        && cats.len() != n
    {
        return None;
    }
    let target_k = k.clamp(2, n);

    let full_arm_sums: Vec<f64> = matrix.iter().map(|r| r.iter().sum::<f64>()).collect();
    let full_arm_means: Vec<f64> = full_arm_sums.iter().map(|&s| s / n as f64).collect();

    // Compute leave-one-item-out signal loading and residual SD for every item.
    let mut loadings = vec![0.0_f64; n];
    let mut res_sds = vec![0.0_f64; n];
    let mut snrs = vec![0.0_f64; n];
    for i in 0..n {
        // Leave-one-out arm signal y[a] = mean(row[a] without item i), centered.
        let mut y = Vec::with_capacity(m);
        for a in 0..m {
            y.push((full_arm_sums[a] - matrix[a][i]) / (n - 1) as f64);
        }
        let my = y.iter().sum::<f64>() / m as f64;
        for v in &mut y {
            *v -= my;
        }
        let x_mean = (0..m).map(|a| matrix[a][i]).sum::<f64>() / m as f64;
        let x: Vec<f64> = (0..m).map(|a| matrix[a][i] - x_mean).collect();
        let syy: f64 = y.iter().map(|v| v * v).sum();
        let sxy: f64 = x.iter().zip(&y).map(|(xi, yi)| xi * yi).sum();
        let beta = if syy > 0.0 { sxy / syy } else { 0.0 };
        let rss: f64 = x.iter().zip(&y).map(|(xi, yi)| (xi - beta * yi).powi(2)).sum();
        // OLS with intercept + slope has m - 2 residual degrees of freedom; at m == 2 every line fits with rss == 0,
        // so fall back to ranking directly by signal loading `beta` rather than magnifying noise by 1e6.
        let res_sd = if m > 2 { (rss / (m - 2) as f64).sqrt() } else { 0.0 };
        let snr = if m <= 2 {
            beta
        } else if res_sd > 1e-12 {
            beta / res_sd
        } else if beta > 0.0 {
            1e6 * beta
        } else if beta < 0.0 {
            -1e6 * beta.abs()
        } else {
            0.0
        };
        loadings[i] = beta;
        res_sds[i] = res_sd;
        snrs[i] = snr;
    }

    let mut chosen: Vec<usize> = Vec::with_capacity(target_k);
    let mut chosen_set = vec![false; n];
    let mut covered_cats: BTreeSet<&str> = BTreeSet::new();

    for step in 0..target_k {
        let mut candidates: Vec<usize> = (0..n).filter(|&i| !chosen_set[i]).collect();
        if stratified && let Some(cats) = categories {
            let uncovered: Vec<usize> =
                candidates.iter().copied().filter(|&i| !covered_cats.contains(cats[i])).collect();
            if !uncovered.is_empty() {
                candidates = uncovered;
            }
        }

        let best = if step == 0 {
            // Seed with the single highest leave-one-out SNR item (preferring positive alignment).
            candidates
                .into_iter()
                .max_by(|&a, &b| {
                    snrs[a]
                        .total_cmp(&snrs[b])
                        .then_with(|| loadings[a].total_cmp(&loadings[b]))
                        .then_with(|| b.cmp(&a))
                })
                .expect("at least one remaining candidate")
        } else {
            let mut trial = Vec::with_capacity(chosen.len() + 1);
            trial.extend_from_slice(&chosen);
            trial.push(0);
            let last = trial.len() - 1;
            let mut best_idx = candidates[0];
            let mut best_score = f64::NEG_INFINITY;
            for cand in candidates {
                trial[last] = cand;
                let sub = submatrix(matrix, &trial);
                let g = g_study(&sub).map_or(0.0, |s| s.g_relative);
                let corr = pearson(&arm_means_of(matrix, &trial), &full_arm_means).unwrap_or(0.0);
                // Reward high relative reliability aligned with full-benchmark arm ordering; tie-break by item SNR.
                let score = if corr > 0.0 { g * corr + 1e-4 * snrs[cand].clamp(-100.0, 100.0) } else { corr - 1.0 };
                if score > best_score {
                    best_score = score;
                    best_idx = cand;
                }
            }
            best_idx
        };

        chosen.push(best);
        chosen_set[best] = true;
        if let Some(cats) = categories {
            covered_cats.insert(cats[best]);
        }
    }

    let selected = g_study(&submatrix(matrix, &chosen))?;
    let arm_mean_corr = pearson(&arm_means_of(matrix, &chosen), &full_arm_means).map(round3);
    let mut rank_of = vec![None; n];
    for (r, &idx) in chosen.iter().enumerate() {
        rank_of[idx] = Some(r + 1);
    }
    let item_scores: Vec<ItemScore> = (0..n)
        .map(|i| ItemScore {
            index: i,
            signal_loading: round6(loadings[i]),
            residual_sd: round6(res_sds[i]),
            snr: round3(snrs[i].clamp(-1e6, 1e6)),
            selected: chosen_set[i],
            rank: rank_of[i],
        })
        .collect();

    let in_sample_warning = (m < 5).then(|| {
        format!(
            "selected G and arm-mean correlation are evaluated in-sample on {m} arms; greedy selection with <5 arms \
             can overfit noise — verify ranking on a held-out arm"
        )
    });

    Some(SelectionResult {
        random_g_at_k: round3(g_at_n(&full, target_k)),
        random_phi_at_k: round3(phi_at_n(&full, target_k)),
        full,
        selected,
        arm_mean_corr,
        in_sample_warning,
        selected_indices: chosen,
        item_scores,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g_study_separates_item_difficulty_from_arm_signal_and_error() {
        // 4 arms with clear separation (+0, +1, +2, +3), across 4 items with huge shared item difficulty (+0..+30)
        // and tiny interaction noise. Relative G should be ~1.0 (item difficulty cancels), while absolute Phi is lower!
        let item_offset = [0.0, 10.0, 20.0, 30.0];
        let noise = [
            [0.01, -0.01, 0.02, -0.02],
            [-0.02, 0.01, -0.01, 0.02],
            [0.01, 0.02, -0.02, -0.01],
            [-0.01, -0.02, 0.01, 0.02],
        ];
        let matrix: Vec<Vec<f64>> =
            (0..4).map(|a| (0..4).map(|i| a as f64 + item_offset[i] + noise[a][i]).collect()).collect();

        let st = g_study(&matrix).unwrap();
        assert!(st.g_relative > 0.999, "relative G should cancel item difficulty: {st:?}");
        assert!(st.phi_absolute < 0.15, "absolute Phi should reflect large item difficulty: {st:?}");
        assert!(st.reliable);
        assert_eq!(st.items_for_g90, Some(1));
        assert!(st.item_share_pct > 95.0, "{st:?}");
    }

    #[test]
    fn signal_informed_selector_beats_random_subsampling_on_noisy_benchmark() {
        // 4 arms with true signal [0.01, 0.04, 0.08, 0.15] (like FP8, INT8, FitQ, INT4 KL).
        // Items 0..4 are clean high-signal items; items 4..40 are noisy distractors.
        let true_arm = [0.01, 0.04, 0.08, 0.15];
        let n = 40;
        let mut matrix = vec![vec![0.0; n]; 4];
        for (a, &sig) in true_arm.iter().enumerate() {
            for (i, cell) in matrix[a].iter_mut().enumerate() {
                if i < 4 {
                    // Clean discriminating items with different base offsets.
                    let tiny = (((a * 7 + i * 13) % 5) as f64 - 2.0) * 0.0005;
                    *cell = sig * (1.0 + 0.1 * i as f64) + 0.01 * i as f64 + tiny;
                } else {
                    // High-noise distractor items whose arm×item interaction swamps the arm signal.
                    let hash = ((a * 31 + i * 17 + a * i * 13) % 23) as f64 / 22.0 - 0.5;
                    *cell = 0.05 + 0.20 * hash;
                }
            }
        }

        // Selecting 10% (4 of 40 items) should recover the 4 clean signal items and vastly beat random G(4)!
        let sel = select_items(&matrix, 4, None, false).unwrap();
        assert!(
            sel.selected.g_relative > sel.random_g_at_k + 0.25,
            "signal-informed G={} should vastly exceed random G(4)={}",
            sel.selected.g_relative,
            sel.random_g_at_k
        );
        assert!(sel.selected.g_relative >= 0.95, "{sel:?}");
        assert!(sel.arm_mean_corr.unwrap() > 0.90, "{sel:?}");
        let sel_means = arm_means_of(&matrix, &sel.selected_indices);
        assert!(pearson(&sel_means, &true_arm).unwrap() > 0.999, "selected means should recover true signal");
        let mut chosen = sel.selected_indices.clone();
        chosen.sort_unstable();
        assert_eq!(chosen, vec![0, 1, 2, 3]);
    }

    #[test]
    fn stratified_selection_covers_every_category_first() {
        let true_arm = [0.01, 0.05, 0.12];
        let cats = ["code", "code", "math", "prose", "tools"];
        let mut matrix = vec![vec![0.0; 5]; 3];
        for (a, &sig) in true_arm.iter().enumerate() {
            matrix[a][0] = sig * 1.0;
            matrix[a][1] = sig * 1.05;
            matrix[a][2] = sig * 0.9 + (a as f64 - 1.0) * 0.002;
            matrix[a][3] = sig * 0.8 + ((a * 3) % 2) as f64 * 0.003;
            matrix[a][4] = sig * 0.85 + ((a + 1) % 2) as f64 * 0.002;
        }
        let sel = select_items(&matrix, 4, Some(&cats), true).unwrap();
        let chosen_cats: BTreeSet<&str> = sel.selected_indices.iter().map(|&i| cats[i]).collect();
        assert_eq!(chosen_cats.len(), 4, "stratified k=4 must cover all 4 categories: {chosen_cats:?}");
    }

    #[test]
    fn sub_micro_kl_variances_are_preserved_and_small_arm_guards_work() {
        // High-fidelity quants (~0.001 nats KL) have var_arm ~ 1e-7, which round6 used to truncate to 0.0!
        let true_arm = [0.0005, 0.0010, 0.0015, 0.0020, 0.0025];
        let matrix: Vec<Vec<f64>> = true_arm
            .iter()
            .enumerate()
            .map(|(a, &sig)| (0..6).map(|i| sig + 0.0002 * i as f64 + (((a + i) % 2) as f64 - 0.5) * 2e-5).collect())
            .collect();
        let sel = select_items(&matrix, 3, None, false).unwrap();
        assert!(sel.full.var_arm > 0.0 && sel.full.var_arm < 1e-5, "{:?}", sel.full);
        assert!(sel.random_g_at_k > 0.90, "sub-1e-6 var_arm must not collapse random_g_at_k: {sel:?}");
        assert!(sel.in_sample_warning.is_none(), "5 arms should not emit small-arm warning");

        // At m == 2 arms, OLS has 0 residual df: SNR must equal beta (not 1e6 * beta) and warning must be present.
        let two_arm = vec![vec![0.001, 0.002, 0.003], vec![0.002, 0.004, 0.006]];
        let sel2 = select_items(&two_arm, 2, None, false).unwrap();
        assert!(sel2.in_sample_warning.is_some());
        for s in &sel2.item_scores {
            assert!(s.snr.abs() < 10.0, "m=2 SNR must not degenerate to 1e6 * beta: {s:?}");
        }
    }
}
