//! The paired sequential rule a speed verdict applies to each shape.
//!
//! Each pair of blocks (base and candidate on the same prompts) gives d = ln(candidate / base), signed so positive is
//! faster. From `min_pairs` on, every new pair is a look: with the mean d̄ and a Student t half-width h, the shape is a
//! `gain` when d̄ − h > 0, a `regression` when d̄ + h < −margin, `flat` when d̄ − h > −margin (and not a gain), and
//! `undecided` otherwise. The t level of every look is a per-look α′ chosen by simulation so that each one-sided error
//! stays at α over all the looks. Across boots the half-width adds the boot floor at the normal quantile of α′.

use std::fmt;

use serde::{Deserialize, Serialize};
use statrs::distribution::{ChiSquared, ContinuousCDF, Normal, StudentsT};

/// Which way a deciding statistic is faster: decode rates are higher, step times lower.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Faster {
    Higher,
    Lower,
}

/// d = ln(candidate / base), signed so positive means the candidate is faster; None unless both are positive and
/// finite.
pub fn speed_log_ratio(base: f64, candidate: f64, faster: Faster) -> Option<f64> {
    let ok = |x: f64| x.is_finite() && x > 0.0;
    if !ok(base) || !ok(candidate) {
        return None;
    }
    let d = candidate.ln() - base.ln();
    Some(match faster {
        Faster::Higher => d,
        Faster::Lower => -d,
    })
}

/// Count, mean and sample standard deviation of per-pair log ratios.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PairedSummary {
    pub n: usize,
    pub mean: f64,
    pub sd: f64,
}

/// None under two pairs or with a non-finite pair: dropping a pair would silently break the pairing.
pub fn paired_summary(d: &[f64]) -> Option<PairedSummary> {
    if d.len() < 2 || d.iter().any(|x| !x.is_finite()) {
        return None;
    }
    Some(PairedSummary { n: d.len(), mean: super::mean(d)?, sd: super::stdev(d)? })
}

/// A shape's outcome at one look.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Decision {
    Gain,
    Regression,
    Flat,
    Undecided,
}

impl Decision {
    pub fn as_str(self) -> &'static str {
        match self {
            Decision::Gain => "gain",
            Decision::Regression => "regression",
            Decision::Flat => "flat",
            Decision::Undecided => "undecided",
        }
    }
}

impl fmt::Display for Decision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The rule at one look. `flat` is an equivalence statement (any slowdown is credibly inside the margin), never an
/// absence of evidence; a NaN mean is `undecided`.
pub fn decide(mean: f64, half_width: f64, margin: f64) -> Decision {
    if mean - half_width > 0.0 {
        Decision::Gain
    } else if mean + half_width < -margin {
        Decision::Regression
    } else if mean - half_width > -margin {
        Decision::Flat
    } else {
        Decision::Undecided
    }
}

/// One look: the pairs so far, the half-width at that look's level and the decision.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Look {
    pub summary: PairedSummary,
    pub half_width: f64,
    pub decision: Decision,
}

/// Per-look one-sided levels α′ by (min_pairs, max_pairs, α): with the t boundary at α′ on every look from min_pairs
/// to max_pairs, the chance that any look crosses it under no effect is α (a Pocock-style boundary on the paired t).
/// Derived by `tests::calibrate` over 1,000,000 seeded null runs (`print_alpha_look_table`, ignored); the test
/// `alpha_look_table_holds` re-derives every row from other seeds.
const ALPHA_LOOK: &[(usize, usize, f64, f64)] = &[
    (3, 8, 0.025, 0.00718),
    (3, 8, 0.05, 0.01607),
    (3, 8, 0.1, 0.03652),
    (3, 12, 0.025, 0.00529),
    (3, 12, 0.05, 0.01195),
    (3, 12, 0.1, 0.02782),
    (3, 16, 0.025, 0.00438),
    (3, 16, 0.05, 0.01000),
    (3, 16, 0.1, 0.02352),
    (3, 24, 0.025, 0.00351),
    (3, 24, 0.05, 0.00806),
    (3, 24, 0.1, 0.01911),
    (4, 8, 0.025, 0.00905),
    (4, 8, 0.05, 0.01988),
    (4, 8, 0.1, 0.04462),
    (4, 12, 0.025, 0.00623),
    (4, 12, 0.05, 0.01408),
    (4, 12, 0.1, 0.03256),
    (4, 16, 0.025, 0.00503),
    (4, 16, 0.05, 0.01149),
    (4, 16, 0.1, 0.02702),
    (4, 24, 0.025, 0.00392),
    (4, 24, 0.05, 0.00906),
    (4, 24, 0.1, 0.02152),
];

/// Per-look one-sided levels α′ for in-boot sequential monitoring (`min_pairs = 2`, `max_pairs = 2..=16`,
/// `α ∈ {0.025, 0.05, 0.10}`). Derived by `print_inboot_alpha_look_table` over 1,000,000 seeded null runs and verified
/// on independent seeds by `alpha_look_table_holds`.
const INBOOT_ALPHA_LOOK: &[(usize, f64, f64)] = &[
    (2, 0.025, 0.02500),
    (2, 0.05, 0.05000),
    (2, 0.1, 0.10000),
    (3, 0.025, 0.01377),
    (3, 0.05, 0.02883),
    (3, 0.1, 0.06182),
    (4, 0.025, 0.01000),
    (4, 0.05, 0.02156),
    (4, 0.1, 0.04760),
    (5, 0.025, 0.00815),
    (5, 0.05, 0.01775),
    (5, 0.1, 0.03985),
    (6, 0.025, 0.00699),
    (6, 0.05, 0.01543),
    (6, 0.1, 0.03490),
    (7, 0.025, 0.00623),
    (7, 0.05, 0.01384),
    (7, 0.1, 0.03144),
    (8, 0.025, 0.00569),
    (8, 0.05, 0.01263),
    (8, 0.1, 0.02893),
    (9, 0.025, 0.00526),
    (9, 0.05, 0.01170),
    (9, 0.1, 0.02693),
    (10, 0.025, 0.00492),
    (10, 0.05, 0.01098),
    (10, 0.1, 0.02539),
    (11, 0.025, 0.00465),
    (11, 0.05, 0.01037),
    (11, 0.1, 0.02403),
    (12, 0.025, 0.00442),
    (12, 0.05, 0.00988),
    (12, 0.1, 0.02295),
    (13, 0.025, 0.00422),
    (13, 0.05, 0.00945),
    (13, 0.1, 0.02204),
    (14, 0.025, 0.00403),
    (14, 0.05, 0.00910),
    (14, 0.1, 0.02125),
    (15, 0.025, 0.00388),
    (15, 0.05, 0.00877),
    (15, 0.1, 0.02055),
    (16, 0.025, 0.00375),
    (16, 0.05, 0.00848),
    (16, 0.1, 0.01992),
];

/// Calibrated per-look one-sided level for `Rule::inboot` (`min_pairs = 2`): exact from [`INBOOT_ALPHA_LOOK`] for
/// common caps (`2..=16`) and levels (`0.025`, `0.05`, `0.10`), conservative ratio scaling for intermediate levels in
/// `[0.025, 0.5)`, and Bonferroni `alpha / (max_pairs - 1)` otherwise.
fn inboot_alpha_look(max_pairs: usize, alpha: f64) -> f64 {
    if max_pairs <= 2 {
        return alpha;
    }
    if let Some(&(_, _, level)) =
        INBOOT_ALPHA_LOOK.iter().find(|&&(hi, a, _)| hi == max_pairs && (a - alpha).abs() < 1e-12)
    {
        return level;
    }
    // For smaller α, the calibrated per-look ratio α′/α shrinks toward Bonferroni 1/(max_pairs - 1), so scaling by the
    // calibrated ratio at the next-lower α in the table stays conservative (FWER <= α) with no cliff.
    if alpha >= 0.025 {
        let base_a = if alpha >= 0.10 {
            0.10
        } else if alpha >= 0.05 {
            0.05
        } else {
            0.025
        };
        if let Some(&(_, _, base_level)) =
            INBOOT_ALPHA_LOOK.iter().find(|&&(hi, a, _)| hi == max_pairs && (a - base_a).abs() < 1e-12)
        {
            return (alpha * (base_level / base_a)).min(alpha);
        }
    }
    alpha / (max_pairs - 1) as f64
}

/// The baked per-look level for these looks and α, if that combination was calibrated.
pub fn alpha_look(min_pairs: usize, max_pairs: usize, alpha: f64) -> Option<f64> {
    ALPHA_LOOK
        .iter()
        .find(|&&(lo, hi, a, _)| lo == min_pairs && hi == max_pairs && (a - alpha).abs() < 1e-12)
        .map(|&(.., a)| a)
}

/// The calibrated combinations, for error messages: (min_pairs, max_pairs, α).
pub fn calibrated() -> impl Iterator<Item = (usize, usize, f64)> {
    ALPHA_LOOK.iter().map(|&(lo, hi, a, _)| (lo, hi, a))
}

/// The value a Student t with `df` degrees of freedom exceeds with probability `p`.
fn t_upper(p: f64, df: f64) -> f64 {
    StudentsT::new(0.0, 1.0, df).expect("df is positive").inverse_cdf(1.0 - p)
}

/// The one-sided 95 % upper confidence bound of a boot floor `sd` estimated from `boots` boots (boots − 1 degrees of
/// freedom): sd × √(df / χ²₀.₀₅(df)). A few boots can show that boot variance is large, never that it is small, so
/// the rule must not trust the estimate itself: three boots give 4.4 × it, two give 16 ×.
pub fn floor_upper_bound(sd: f64, boots: usize) -> Result<f64, String> {
    if !(sd.is_finite() && sd >= 0.0) {
        return Err("a boot floor's sd must be a finite number >= 0".into());
    }
    if boots < 2 {
        return Err("a boot floor needs at least two boots".into());
    }
    let df = (boots - 1) as f64;
    let q = ChiSquared::new(df).map_err(|e| e.to_string())?.inverse_cdf(0.05);
    Ok(sd * (df / q).sqrt())
}

/// One shape's rule: margin, looks, per-look level and boot floor, with every look's critical t computed once.
#[derive(Debug, Clone, PartialEq)]
pub struct Rule {
    margin: f64,
    boot_floor: f64,
    min_pairs: usize,
    alpha_look: f64,
    /// Critical t of the looks min_pairs..=max_pairs, in order.
    critical_t: Vec<f64>,
    /// The normal quantile at the per-look level, which scales the boot floor.
    floor_z: f64,
}

impl Rule {
    /// `margin` is a log ratio (0.01 ≈ 1 %). `boot_floor` is the standard deviation of ln(boot 2 / boot 1) for one
    /// build (its upper bound), 0 when both arms share a boot. One boot offset is common to every pair, so the spread
    /// of d cannot see it: it adds to the half-width at the normal quantile of the per-look level, never at t, whose
    /// heavy tail at three pairs pays for estimating the spread from few pairs, which a given floor does not need.
    pub fn new(margin: f64, alpha: f64, min_pairs: usize, max_pairs: usize, boot_floor: f64) -> Result<Self, String> {
        let a = alpha_look(min_pairs, max_pairs, alpha).ok_or_else(|| {
            format!("no calibrated per-look level for min_pairs {min_pairs}, max_pairs {max_pairs}, alpha {alpha}")
        })?;
        Self::with_alpha_look(margin, a, min_pairs, max_pairs, boot_floor)
    }

    /// The same rule at an explicit per-look level, for calibration.
    pub fn with_alpha_look(
        margin: f64,
        alpha_look: f64,
        min_pairs: usize,
        max_pairs: usize,
        boot_floor: f64,
    ) -> Result<Self, String> {
        // Two pairs leave one degree of freedom: t is then Cauchy and its critical value runs into the dozens.
        if min_pairs < 3 || max_pairs < min_pairs {
            return Err("looks need min_pairs >= 3 and max_pairs >= min_pairs".into());
        }
        Self::build(margin, alpha_look, min_pairs, max_pairs, boot_floor)
    }

    /// Tighter in-boot sequential rule (`min_pairs = 2`, `boot_floor = 0.0`) for short interleaved OFF/ON pairs on one
    /// running server, where boot-to-boot variance cancels within every pair.
    pub fn inboot(margin: f64, alpha: f64, max_pairs: usize) -> Result<Self, String> {
        if !(alpha.is_finite() && alpha > 0.0 && alpha < 0.5) {
            return Err("alpha must be in (0, 0.5)".into());
        }
        let max_pairs = max_pairs.max(2);
        let per_look = inboot_alpha_look(max_pairs, alpha);
        Self::build(margin, per_look, 2, max_pairs, 0.0)
    }

    fn build(
        margin: f64,
        alpha_look: f64,
        min_pairs: usize,
        max_pairs: usize,
        boot_floor: f64,
    ) -> Result<Self, String> {
        if !(margin.is_finite() && margin > 0.0) {
            return Err("margin must be a positive finite log ratio".into());
        }
        if !(boot_floor.is_finite() && boot_floor >= 0.0) {
            return Err("boot floor must be a finite number >= 0".into());
        }
        if !(alpha_look > 0.0 && alpha_look < 0.5) {
            return Err("per-look level must be in (0, 0.5)".into());
        }
        if min_pairs < 2 || max_pairs < min_pairs {
            return Err("looks need min_pairs >= 2 and max_pairs >= min_pairs".into());
        }
        let critical_t = (min_pairs..=max_pairs).map(|n| t_upper(alpha_look, (n - 1) as f64)).collect();
        let floor_z = Normal::standard().inverse_cdf(1.0 - alpha_look);
        Ok(Rule { margin, boot_floor, min_pairs, alpha_look, critical_t, floor_z })
    }

    /// The same looks with the per-look level shared among `tests` tests (Bonferroni), and no boot floor: for checks
    /// run once per shape and arm, whose false alarms would otherwise add up.
    pub fn shared_among(&self, tests: usize) -> Result<Rule, String> {
        Self::build(self.margin, self.alpha_look / tests.max(1) as f64, self.min_pairs, self.max_pairs(), 0.0)
    }

    pub fn margin(&self) -> f64 {
        self.margin
    }
    pub fn boot_floor(&self) -> f64 {
        self.boot_floor
    }
    /// The multiplier of the boot floor in every half-width.
    pub fn floor_z(&self) -> f64 {
        self.floor_z
    }
    pub fn alpha_look(&self) -> f64 {
        self.alpha_look
    }
    pub fn min_pairs(&self) -> usize {
        self.min_pairs
    }
    pub fn max_pairs(&self) -> usize {
        self.min_pairs + self.critical_t.len() - 1
    }

    /// Critical t at the look on `n` pairs; None outside the calibrated looks.
    pub fn critical_t(&self, n: usize) -> Option<f64> {
        self.critical_t.get(n.checked_sub(self.min_pairs)?).copied()
    }

    /// The rule on exactly these pairs; None outside the calibrated looks or with a non-finite pair. The half-width is
    /// t·s/√n + z·floor: for the two independent errors, the sum of their quantiles is at least the quantile of their
    /// sum, so the level holds without the floor paying t.
    pub fn look(&self, d: &[f64]) -> Option<Look> {
        let t = self.critical_t(d.len())?;
        let summary = paired_summary(d)?;
        let half_width = t * summary.sd / (summary.n as f64).sqrt() + self.floor_z * self.boot_floor;
        Some(Look { summary, half_width, decision: decide(summary.mean, half_width, self.margin) })
    }

    /// Replays the looks in order and keeps the first decided one (the last look while none decides), so a shape stops
    /// at its decision while other shapes need more pairs; pairs past max_pairs are ignored. α′ bounds the chance that
    /// any look crosses a boundary, so this choice of look keeps each one-sided error under α. None before the first
    /// look, or when a non-finite pair comes before any decision.
    pub fn sequential(&self, d: &[f64]) -> Option<Look> {
        let mut last = None;
        for n in self.min_pairs..=d.len().min(self.max_pairs()) {
            let look = self.look(&d[..n])?;
            if look.decision != Decision::Undecided {
                return Some(look);
            }
            last = Some(look);
        }
        last
    }

    /// For a shape that must show a gain: a first `flat` does not end the search, since a real gain often looks flat
    /// at three pairs. The first `gain` or `regression` wins; else the latest `flat` look if any look was flat; else
    /// the last look. Gain and regression are still the first crossings of their boundaries, so α′ bounds them as in
    /// [`Rule::sequential`]; flat needs some look to have crossed the flat boundary, which α′ bounds at the margin.
    pub fn seeking_gain(&self, d: &[f64]) -> Option<Look> {
        let (mut flat, mut last) = (None, None);
        for n in self.min_pairs..=d.len().min(self.max_pairs()) {
            let look = self.look(&d[..n])?;
            match look.decision {
                Decision::Gain | Decision::Regression => return Some(look),
                Decision::Flat => flat = Some(look),
                Decision::Undecided => {}
            }
            last = Some(look);
        }
        flat.or(last)
    }

    /// The boot floor alone fills the margin: an unchanged build can never be called flat, however many pairs agree.
    pub fn never_flat(&self) -> bool {
        self.floor_z * self.boot_floor >= self.margin
    }

    /// The smallest look size within the calibrated looks at which the half-width for these observed pairs (their
    /// mean and spread, the boot floor included) would leave `undecided`: the estimate a MORE prints. The threshold is
    /// the flat boundary `mean + margin` (the lower edge clearing `-margin`) when the mean is above `-margin`, and the
    /// regression boundary `-(mean + margin)` (the upper edge clearing `-margin`) below it. None when no look within
    /// the cap clears it, including an observed mean exactly on `-margin`, which the strict comparisons never cross.
    /// It uses the observed sd for every look: an estimate at this variance, never an outcome.
    pub fn pairs_to_decide(&self, summary: &PairedSummary) -> Option<usize> {
        if !(summary.mean.is_finite() && summary.sd.is_finite() && summary.sd >= 0.0) {
            return None;
        }
        let boundary =
            if summary.mean > -self.margin { summary.mean + self.margin } else { -(summary.mean + self.margin) };
        if boundary <= 0.0 {
            return None;
        }
        (self.min_pairs..=self.max_pairs()).find(|&n| {
            self.critical_t(n)
                .is_some_and(|t| t * summary.sd / (n as f64).sqrt() + self.floor_z * self.boot_floor < boundary)
        })
    }
}

/// Which arm runs first within a pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArmOrder {
    BaseFirst,
    CandidateFirst,
}

impl ArmOrder {
    pub fn as_str(self) -> &'static str {
        match self {
            ArmOrder::BaseFirst => "base, candidate",
            ArmOrder::CandidateFirst => "candidate, base",
        }
    }
    fn other(self) -> Self {
        match self {
            ArmOrder::BaseFirst => ArmOrder::CandidateFirst,
            ArmOrder::CandidateFirst => ArmOrder::BaseFirst,
        }
    }
}

impl fmt::Display for ArmOrder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The arm order of pair `index` (from 0). Pairs come in groups of two that run both orders, the group's first order
/// drawn from the seed (RMIT): a linear drift then cancels over each group instead of favouring one arm.
pub fn pair_order(seed: &str, index: usize) -> ArmOrder {
    let mut rng = crate::workload::Rng::new(&format!("arm-order/{seed}/{}", index / 2));
    let first = if rng.next_u64() & 1 == 0 { ArmOrder::BaseFirst } else { ArmOrder::CandidateFirst };
    if index.is_multiple_of(2) { first } else { first.other() }
}

/// Seeded draws for the simulations that check the rule and the verdict's controls.
#[cfg(test)]
pub(crate) mod sim {
    use crate::workload::Rng;

    /// Standard normal draws (Box–Muller) from the crate's seeded generator, which has no distribution sampler.
    pub(crate) struct Gauss {
        rng: Rng,
        spare: Option<f64>,
    }

    impl Gauss {
        pub(crate) fn new(seed: &str) -> Self {
            Gauss { rng: Rng::new(seed), spare: None }
        }
        pub(crate) fn uniform(&mut self) -> f64 {
            ((self.rng.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        }
        pub(crate) fn next(&mut self) -> f64 {
            if let Some(z) = self.spare.take() {
                return z;
            }
            let (r, theta) = ((-2.0 * self.uniform().ln()).sqrt(), std::f64::consts::TAU * self.uniform());
            self.spare = Some(r * theta.sin());
            r * theta.cos()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::sim::Gauss;
    use super::*;

    /// The paired t statistic of every look 2..=`max` over `runs` runs with no effect, `max - 1` values per run.
    fn null_t_paths(max: usize, runs: usize, seed: &str) -> Vec<f64> {
        let mut g = Gauss::new(seed);
        let mut out = Vec::with_capacity(runs * (max - 1));
        for _ in 0..runs {
            let (mut mean, mut m2) = (0.0, 0.0);
            for n in 1..=max {
                // Welford: one pass, stable.
                let x = g.next();
                let delta = x - mean;
                mean += delta / n as f64;
                m2 += delta * (x - mean);
                if n >= 2 {
                    let sd = (m2 / (n - 1) as f64).sqrt();
                    out.push(if sd == 0.0 { 0.0 } else { mean / (sd / (n as f64).sqrt()) });
                }
            }
        }
        out
    }

    /// The per-look level at which some look in min..=max crosses the t boundary in a fraction `alpha` of the null
    /// paths (bisection: that fraction grows with the level, from at most alpha at the Bonferroni level to at least
    /// alpha at alpha itself).
    fn calibrate(paths: &[f64], path_max: usize, min: usize, max: usize, alpha: f64) -> f64 {
        let width = path_max - 1;
        let runs = paths.len() / width;
        let crossing = |level: f64| {
            let crit: Vec<f64> = (min..=max).map(|n| t_upper(level, (n - 1) as f64)).collect();
            let hits = paths
                .chunks_exact(width)
                .filter(|p| p[min - 2..=max - 2].iter().zip(&crit).any(|(t, c)| t > c))
                .count();
            hits as f64 / runs as f64
        };
        let (mut lo, mut hi) = (alpha / (max - min + 1) as f64, alpha);
        for _ in 0..18 {
            let mid = 0.5 * (lo + hi);
            if crossing(mid) <= alpha { lo = mid } else { hi = mid }
        }
        0.5 * (lo + hi)
    }

    fn table_max() -> usize {
        calibrated().map(|(_, hi, _)| hi).max().expect("table is not empty")
    }

    #[test]
    #[ignore = "derives the baked table: cargo test --release print_alpha_look_table -- --ignored --nocapture"]
    fn print_alpha_look_table() {
        let max = 24;
        let paths = null_t_paths(max, 1_000_000, "alpha-look/bake");
        for (lo, hi) in [(3, 8), (3, 12), (3, 16), (3, 24), (4, 8), (4, 12), (4, 16), (4, 24)] {
            for alpha in [0.025, 0.05, 0.10] {
                println!("    ({lo}, {hi}, {alpha}, {:.5}),", calibrate(&paths, max, lo, hi, alpha));
            }
        }
    }

    #[test]
    #[ignore = "derives the baked inboot table: cargo test --release print_inboot_alpha_look_table -- --ignored --nocapture"]
    fn print_inboot_alpha_look_table() {
        let max = 16;
        let paths = null_t_paths(max, 1_000_000, "inboot-alpha-look/bake");
        for hi in 2..=max {
            for alpha in [0.025, 0.05, 0.10] {
                println!("    ({hi}, {alpha}, {:.5}),", calibrate(&paths, max, 2, hi, alpha));
            }
        }
    }

    #[test]
    fn alpha_look_table_holds() {
        let max = table_max();
        let paths = null_t_paths(max, 40_000, "alpha-look/check");
        for (lo, hi, alpha) in calibrated() {
            let baked = alpha_look(lo, hi, alpha).unwrap();
            let derived = calibrate(&paths, max, lo, hi, alpha);
            assert!((derived / baked - 1.0).abs() < 0.12, "({lo}, {hi}, {alpha}): baked {baked}, derived {derived}");
        }
        for &(hi, alpha, baked) in INBOOT_ALPHA_LOOK {
            let derived = calibrate(&paths, max, 2, hi, alpha);
            assert!(
                (derived / baked - 1.0).abs() < 0.12,
                "inboot (2, {hi}, {alpha}): baked {baked}, derived {derived}"
            );
        }
        // The plan's scratch Monte Carlo found about 0.013 for looks at 3 to 12 pairs and α = 5 %.
        assert!((0.0115..0.0135).contains(&alpha_look(3, 12, 0.05).unwrap()));
    }

    #[test]
    fn t_quantiles_match_published_tables() {
        for (p, df, want) in
            [(0.025, 10.0, 2.228139), (0.005, 2.0, 9.924843), (0.05, 2.0, 2.919986), (0.01, 5.0, 3.36493)]
        {
            let got = t_upper(p, df);
            assert!((got - want).abs() < 1e-5, "t({p}, {df}) = {got}, want {want}");
        }
    }

    #[test]
    fn speed_log_ratio_is_positive_when_faster() {
        let up = speed_log_ratio(100.0, 110.0, Faster::Higher).unwrap();
        assert!((up - 1.1f64.ln()).abs() < 1e-15);
        let step = speed_log_ratio(10.0, 9.0, Faster::Lower).unwrap();
        assert!((step - (10.0f64 / 9.0).ln()).abs() < 1e-15);
        for (b, c) in [(0.0, 1.0), (1.0, -1.0), (f64::NAN, 1.0), (1.0, f64::INFINITY)] {
            assert_eq!(speed_log_ratio(b, c, Faster::Higher), None);
        }
    }

    #[test]
    fn decision_boundaries() {
        let m = 0.01;
        assert_eq!(decide(0.0021, 0.002, m), Decision::Gain);
        // Touching a boundary does not cross it.
        assert_eq!(decide(0.002, 0.002, m), Decision::Flat);
        assert_eq!(decide(-0.005, 0.004, m), Decision::Flat);
        assert_eq!(decide(-0.006, 0.004, m), Decision::Undecided);
        assert_eq!(decide(-0.007, 0.004, m), Decision::Undecided);
        assert_eq!(decide(-0.0141, 0.004, m), Decision::Regression);
        assert_eq!(decide(-0.014, 0.004, m), Decision::Undecided);
        // A wide interval over both boundaries decides nothing.
        assert_eq!(decide(0.0, 0.05, m), Decision::Undecided);
        // A loss inside the margin, measured precisely, is flat.
        assert_eq!(decide(-0.008, 0.001, m), Decision::Flat);
        // Without noise every pair agrees.
        assert_eq!(decide(0.0, 0.0, m), Decision::Flat);
        assert_eq!(decide(1e-9, 0.0, m), Decision::Gain);
        assert_eq!(decide(f64::NAN, 0.001, m), Decision::Undecided);
    }

    #[test]
    fn look_adds_the_boot_floor_at_the_normal_quantile() {
        let rule = Rule::with_alpha_look(0.01, 0.05, 3, 12, 0.0).unwrap();
        let d = [0.01, 0.02, 0.03];
        let look = rule.look(&d).unwrap();
        assert_eq!(look.summary, PairedSummary { n: 3, mean: 0.02, sd: 0.01 });
        let (t, z) = (2.919986, 1.644854);
        assert!((look.half_width - t * 0.01 / 3f64.sqrt()).abs() < 1e-7, "{look:?}");
        assert_eq!(look.decision, Decision::Gain);
        let floored = Rule::with_alpha_look(0.01, 0.05, 3, 12, 0.02).unwrap().look(&d).unwrap();
        assert!((floored.half_width - (t * 0.01 / 3f64.sqrt() + z * 0.02)).abs() < 1e-6, "{floored:?}");
        assert_eq!(floored.decision, Decision::Undecided);
        // The floor bounds the half-width however many pairs agree.
        assert!(floored.half_width > z * 0.02);
        // At the third look t is 6.2: a floor of 0.2 % times t alone would fill most of a 1 % margin, and three tight
        // pairs could not be flat; at z (2.26) they are.
        let early = Rule::new(0.01, 0.05, 3, 12, 0.002).unwrap();
        assert!((early.floor_z() - 2.259).abs() < 0.01, "{}", early.floor_z());
        let look = early.look(&[0.0005, -0.0005, 0.0]).unwrap();
        assert_eq!(look.decision, Decision::Flat, "{look:?}");
        assert!(look.half_width < 0.007, "{look:?}");
    }

    #[test]
    fn looks_exist_only_inside_the_calibration() {
        let rule = Rule::new(0.01, 0.05, 3, 12, 0.0).unwrap();
        assert_eq!((rule.min_pairs(), rule.max_pairs()), (3, 12));
        assert!(rule.look(&[0.0, 0.01]).is_none());
        assert!(rule.look(&[0.0; 13]).is_none());
        assert!(rule.look(&[0.0, f64::NAN, 0.01]).is_none());
        assert!(rule.sequential(&[0.0, 0.01]).is_none());
        // Critical t falls as pairs accumulate: about 6.2 at three pairs, 2.6 at twelve (the plan's figures).
        let (first, last) = (rule.critical_t(3).unwrap(), rule.critical_t(12).unwrap());
        assert!((first - 6.2).abs() < 0.3 && (last - 2.6).abs() < 0.1, "{first} {last}");
        assert!(rule.critical_t(2).is_none() && rule.critical_t(13).is_none());
        for (lo, hi, a) in [(3, 10, 0.05), (2, 12, 0.05), (3, 12, 0.07)] {
            assert!(Rule::new(0.01, a, lo, hi, 0.0).is_err(), "({lo}, {hi}, {a})");
        }
        assert!(Rule::new(0.0, 0.05, 3, 12, 0.0).is_err());
        assert!(Rule::new(0.01, 0.05, 3, 12, -0.001).is_err());
    }

    #[test]
    fn sequential_keeps_the_first_decision() {
        let rule = Rule::new(0.01, 0.05, 3, 12, 0.0).unwrap();
        // Three tight pairs near zero are flat at the third look; later outliers do not reopen it.
        let mut d = vec![0.0005, -0.0005, 0.0];
        assert_eq!(rule.sequential(&d).unwrap().decision, Decision::Flat);
        d.extend([0.05, -0.05, 0.05]);
        let look = rule.sequential(&d).unwrap();
        assert_eq!((look.summary.n, look.decision), (3, Decision::Flat));
        // Undecided all the way: the last look is reported, and pairs past the cap are ignored.
        let noisy: Vec<f64> = (0..20usize).map(|i| if i.is_multiple_of(2) { 0.03 } else { -0.035 }).collect();
        let look = rule.sequential(&noisy).unwrap();
        assert_eq!((look.summary.n, look.decision), (12, Decision::Undecided));
    }

    #[test]
    fn seeking_gain_looks_past_a_first_flat() {
        let rule = Rule::new(0.01, 0.05, 3, 12, 0.0).unwrap();
        let mut d = vec![0.0005, -0.0005, 0.0];
        d.extend([0.03; 9]);
        assert_eq!(rule.sequential(&d).unwrap().decision, Decision::Flat);
        let look = rule.seeking_gain(&d).unwrap();
        assert_eq!(look.decision, Decision::Gain);
        assert!(look.summary.n > 3, "{look:?}");
        // No gain or regression anywhere: the latest flat look, not the last (undecided) one.
        let mut d = vec![0.0005, -0.0005, 0.0, 0.0004];
        d.extend([0.06, -0.06]);
        let look = rule.seeking_gain(&d).unwrap();
        assert_eq!((look.summary.n, look.decision), (4, Decision::Flat));
        assert_eq!(rule.look(&d).unwrap().decision, Decision::Undecided);
        // A regression after a flat look wins.
        let mut d = vec![0.0005, -0.0005, 0.0];
        d.extend([-0.05; 9]);
        assert_eq!(rule.seeking_gain(&d).unwrap().decision, Decision::Regression);
        assert!(rule.seeking_gain(&[0.0, 0.01]).is_none());
    }

    #[test]
    fn floors_are_inflated_to_their_upper_bound() {
        // χ²₀.₀₅ with 2 and 1 degrees of freedom: 0.102587 and 0.0039321.
        let three = floor_upper_bound(0.01, 3).unwrap();
        assert!((three - 0.01 * (2.0f64 / 0.102587).sqrt()).abs() < 1e-5, "{three}");
        assert!((three / 0.01 - 4.415).abs() < 0.01, "{three}");
        let two = floor_upper_bound(0.01, 2).unwrap();
        assert!((two - 0.01 * (1.0f64 / 0.0039321).sqrt()).abs() < 1e-4, "{two}");
        // The bound tightens towards the estimate as the record grows.
        let many = floor_upper_bound(0.01, 61).unwrap();
        assert!(many > 0.01 && many < 0.0125, "{many}");
        assert!(floor_upper_bound(0.01, 1).is_err() && floor_upper_bound(f64::NAN, 3).is_err());
    }

    #[test]
    fn a_floor_that_fills_the_margin_can_never_be_flat() {
        // About 2.26 × the floor (z at α′ 1.2 %): a 1 % margin needs a floor under 0.44 %.
        let under = Rule::new(0.01, 0.05, 3, 12, 0.0044).unwrap();
        let over = Rule::new(0.01, 0.05, 3, 12, 0.0045).unwrap();
        assert!(!under.never_flat() && over.never_flat());
        assert!(!Rule::new(0.01, 0.05, 3, 12, 0.0).unwrap().never_flat());
        // Even twelve identical pairs: the floor keeps the half-width over the margin.
        assert_eq!(over.sequential(&[0.0; 12]).unwrap().decision, Decision::Undecided);
    }

    #[test]
    fn pairs_to_decide_finds_the_smallest_look_that_clears_the_boundary() {
        let rule = Rule::new(0.01, 0.05, 3, 12, 0.0).unwrap();
        let h = |n: usize, sd: f64| rule.critical_t(n).unwrap() * sd / (n as f64).sqrt();
        // A mean inside the margin needs h under mean + margin; the first look that does is the estimate.
        let inside = PairedSummary { n: 3, mean: 0.002, sd: 0.01 };
        let n = rule.pairs_to_decide(&inside).unwrap();
        assert!((4..=12).contains(&n), "{n}");
        assert!(h(n, inside.sd) < inside.mean + rule.margin());
        assert!((rule.min_pairs()..n).all(|m| h(m, inside.sd) >= inside.mean + rule.margin()), "{n}");
        // Above -margin it is the flat boundary mean + margin (a gain comes later, at a smaller half-width); below
        // it, the regression boundary -(mean + margin).
        let up = PairedSummary { n: 3, mean: 0.02, sd: 0.01 };
        let n = rule.pairs_to_decide(&up).unwrap();
        let boundary = up.mean + rule.margin();
        assert!(h(n, up.sd) < boundary && (rule.min_pairs()..n).all(|m| h(m, up.sd) >= boundary), "{n}");
        let down = PairedSummary { n: 3, mean: -0.03, sd: 0.01 };
        let n = rule.pairs_to_decide(&down).unwrap();
        let boundary = -(down.mean + rule.margin());
        assert!(h(n, down.sd) < boundary && (rule.min_pairs()..n).all(|m| h(m, down.sd) >= boundary), "{n}");
        // A spread the cap cannot tame, a mean on the boundary, and a floor that fills the margin decide nothing.
        assert_eq!(rule.pairs_to_decide(&PairedSummary { n: 3, mean: 0.0, sd: 0.5 }), None);
        assert_eq!(rule.pairs_to_decide(&PairedSummary { n: 3, mean: -0.01, sd: 0.0 }), None);
        let floored = Rule::new(0.01, 0.05, 3, 12, 0.02).unwrap();
        assert_eq!(floored.pairs_to_decide(&PairedSummary { n: 3, mean: 0.0, sd: 0.0 }), None);
        // A mean far from the boundary is already decidable at the first look.
        assert_eq!(rule.pairs_to_decide(&PairedSummary { n: 3, mean: 0.1, sd: 1e-9 }), Some(rule.min_pairs()));
        assert_eq!(rule.pairs_to_decide(&PairedSummary { n: 3, mean: f64::NAN, sd: 0.01 }), None);
    }

    #[test]
    fn pair_order_is_balanced_and_seeded() {
        let orders = |seed: &str| (0..400).map(|i| pair_order(seed, i)).collect::<Vec<_>>();
        let a = orders("s1");
        assert_eq!(a, orders("s1"));
        assert_ne!(a, orders("s2"));
        for g in a.chunks(2) {
            assert_ne!(g[0], g[1], "each group of two pairs runs both orders");
        }
        let base_first = a.iter().step_by(2).filter(|&&o| o == ArmOrder::BaseFirst).count();
        assert!((70..=130).contains(&base_first), "{base_first} of 200 groups start with base");
    }

    /// One simulated comparison: pair noise, true effect, boot offset, contaminated blocks and linear drift.
    #[derive(Debug, Clone, Copy)]
    struct Scenario {
        sigma: f64,
        effect: f64,
        /// Standard deviation of the boot offset common to all pairs (the rule is told the same floor).
        floor: f64,
        /// Chance that a block is contaminated: it runs 5 σ slow.
        contamination: f64,
        /// Log-speed change per block in time order.
        drift: f64,
        /// Order from `pair_order`; otherwise base always runs first.
        randomized: bool,
        /// The rule is told the 95 % bound of a floor estimated from this many boots (drawn per run around `floor`),
        /// instead of `floor` itself.
        calibration: Option<usize>,
    }

    impl Scenario {
        fn new(sigma: f64, effect: f64) -> Self {
            Scenario { sigma, effect, floor: 0.0, contamination: 0.0, drift: 0.0, randomized: true, calibration: None }
        }
    }

    #[derive(Debug, Default)]
    struct Rates {
        gain: f64,
        regression: f64,
        flat: f64,
        undecided: f64,
        mean_pairs: f64,
    }

    fn simulate(s: Scenario, runs: usize, seed: &str) -> Rates {
        simulate_with(s, runs, seed, Rule::sequential)
    }

    fn simulate_with(s: Scenario, runs: usize, seed: &str, method: fn(&Rule, &[f64]) -> Option<Look>) -> Rates {
        let told = Rule::new(0.01, 0.05, 3, 12, s.floor).unwrap();
        let inflation = s.calibration.map(|boots| floor_upper_bound(1.0, boots).unwrap());
        let mut g = Gauss::new(seed);
        let mut r = Rates::default();
        let mut d = Vec::with_capacity(told.max_pairs());
        for run in 0..runs {
            let rule = match (s.calibration, inflation) {
                (Some(boots), Some(k)) => {
                    // The calibration's sd estimate: floor × √(χ²(df) / df).
                    let chi2: f64 = (1..boots).map(|_| g.next().powi(2)).sum();
                    let estimate = s.floor * (chi2 / (boots - 1) as f64).sqrt();
                    Rule { boot_floor: estimate * k, ..told.clone() }
                }
                _ => told.clone(),
            };
            let boot = s.floor * g.next();
            let order_seed = format!("{seed}/{run}");
            d.clear();
            for i in 0..rule.max_pairs() {
                let mut x = s.effect + boot + s.sigma * g.next();
                if s.contamination > 0.0 {
                    // A slow base block reads as a faster candidate, and the reverse.
                    if g.uniform() < s.contamination {
                        x += 5.0 * s.sigma;
                    }
                    if g.uniform() < s.contamination {
                        x -= 5.0 * s.sigma;
                    }
                }
                if s.drift != 0.0 {
                    // The arm that runs second sees one more block of drift.
                    let base_first = !s.randomized || pair_order(&order_seed, i) == ArmOrder::BaseFirst;
                    x += if base_first { s.drift } else { -s.drift };
                }
                d.push(x);
            }
            let look = method(&rule, &d).unwrap();
            *match look.decision {
                Decision::Gain => &mut r.gain,
                Decision::Regression => &mut r.regression,
                Decision::Flat => &mut r.flat,
                Decision::Undecided => &mut r.undecided,
            } += 1.0;
            r.mean_pairs += look.summary.n as f64;
        }
        for x in [&mut r.gain, &mut r.regression, &mut r.flat, &mut r.undecided, &mut r.mean_pairs] {
            *x /= runs as f64;
        }
        r
    }

    const RUNS: usize = 20_000;

    /// The Phase 1 bounds for one noise model: errors on no effect and at the margin, and a clear regression.
    fn assert_bounds(label: &str, base: Scenario) {
        let (zero, margin, clear) = std::thread::scope(|sc| {
            let h0 = sc.spawn(|| simulate(Scenario { effect: 0.0, ..base }, RUNS, &format!("{label}/zero")));
            let h1 = sc.spawn(|| simulate(Scenario { effect: -0.01, ..base }, RUNS, &format!("{label}/margin")));
            let h2 = sc
                .spawn(|| simulate(Scenario { effect: -0.02, sigma: 0.009, ..base }, RUNS, &format!("{label}/clear")));
            (h0.join().unwrap(), h1.join().unwrap(), h2.join().unwrap())
        });
        println!("{label}: zero {zero:?}\n{label}: margin {margin:?}\n{label}: -2 % {clear:?}");
        assert!(zero.gain <= 0.055, "{label}: false gain {}", zero.gain);
        assert!(zero.regression <= 0.055, "{label}: false regression {}", zero.regression);
        assert!(margin.flat <= 0.055, "{label}: flat at the margin {}", margin.flat);
        assert!(margin.regression <= 0.055, "{label}: regression at the margin {}", margin.regression);
        assert!(clear.flat < 0.01, "{label}: a -2 % regression passed as flat {}", clear.flat);
    }

    #[test]
    fn error_rates_hold_with_normal_noise() {
        for sigma in [0.005, 0.009, 0.02] {
            assert_bounds(&format!("normal σ {sigma}"), Scenario::new(sigma, 0.0));
        }
    }

    #[test]
    fn error_rates_hold_with_contaminated_pairs() {
        assert_bounds("contaminated", Scenario { contamination: 0.025, ..Scenario::new(0.009, 0.0) });
    }

    #[test]
    fn error_rates_hold_under_drift_with_randomized_order() {
        assert_bounds("drift", Scenario { drift: 0.009, ..Scenario::new(0.009, 0.0) });
        // With base always first the same drift is a bias the rule cannot see, and a loss at the margin passes as flat:
        // the randomized order is what holds the bound.
        let fixed = Scenario { drift: 0.009, randomized: false, ..Scenario::new(0.009, -0.01) };
        assert!(simulate(fixed, 5_000, "drift/fixed").flat > 0.5);
    }

    /// Phase 1 review, point 3: on a shape named as a gain shape, looking past a first flat keeps false gains under
    /// α and finds a +2 % gain at σ 0.5–0.9 %, which the frozen rule often ends as flat.
    #[test]
    fn seeking_gain_error_rates() {
        let seek = |s: Scenario, label: &str| simulate_with(s, RUNS, &format!("seek/{label}"), Rule::seeking_gain);
        for sigma in [0.005, 0.009, 0.02] {
            let zero = seek(Scenario::new(sigma, 0.0), &format!("{sigma}/zero"));
            let margin = seek(Scenario::new(sigma, -0.01), &format!("{sigma}/margin"));
            println!("seeking gain σ {sigma}: zero {zero:?}\nseeking gain σ {sigma}: margin {margin:?}");
            assert!(zero.gain <= 0.055, "σ {sigma}: false gain {}", zero.gain);
            assert!(zero.regression <= 0.055, "σ {sigma}: false regression {}", zero.regression);
            assert!(margin.flat <= 0.055, "σ {sigma}: flat at the margin {}", margin.flat);
            assert!(margin.regression <= 0.055, "σ {sigma}: regression at the margin {}", margin.regression);
        }
        for sigma in [0.005, 0.009] {
            let up = seek(Scenario::new(sigma, 0.02), &format!("{sigma}/up"));
            let frozen = simulate(Scenario::new(sigma, 0.02), RUNS, &format!("seek/{sigma}/frozen"));
            println!("+2 % at σ {sigma}: seeking {up:?}\n+2 % at σ {sigma}: frozen {frozen:?}");
            assert!(up.gain > 0.99, "σ {sigma}: +2 % found as gain {}", up.gain);
            assert!(frozen.flat > 0.2, "σ {sigma}: the frozen rule ends flat {}", frozen.flat);
        }
    }

    /// The rule told the true floor, the harshest case (a calibrated bound is wider), with the boot offset between the
    /// arms drawn from it once per run and common to every pair.
    #[test]
    fn error_rates_hold_with_a_boot_floor() {
        for (sigma, floor) in [(0.009, 0.002), (0.009, 0.006), (0.004, 0.003), (0.002, 0.002)] {
            assert_bounds(&format!("σ {sigma} floor {floor}"), Scenario { floor, ..Scenario::new(sigma, 0.0) });
        }
    }

    /// Across boots as `verdict` runs it: the rule is told the 95 % bound of a floor estimated from a few boots, the
    /// true offset between the arms' boots is drawn from the floor itself, and a loss at the margin passes as flat at
    /// most α of the time, the calibration's own luck included.
    #[test]
    fn a_calibrated_floor_keeps_false_flat_under_alpha() {
        let cases: Vec<_> = [3, 10, 60]
            .into_iter()
            .flat_map(|boots| {
                [(0.002, 0.001), (0.002, 0.003), (0.009, 0.001), (0.009, 0.003)]
                    .into_iter()
                    .map(move |(sigma, floor)| (boots, sigma, floor))
            })
            .collect();
        std::thread::scope(|sc| {
            let handles: Vec<_> = cases
                .into_iter()
                .map(|(boots, sigma, floor)| {
                    sc.spawn(move || {
                        let label = format!("calibrated {boots} boots σ {sigma} floor {floor}");
                        let s = Scenario { floor, calibration: Some(boots), ..Scenario::new(sigma, -0.01) };
                        let margin = simulate(s, 10_000, &format!("{label}/margin"));
                        let zero = simulate(Scenario { effect: 0.0, ..s }, 10_000, &format!("{label}/zero"));
                        println!("{label}: margin {margin:?}\n{label}: zero {zero:?}");
                        assert!(margin.flat <= 0.05, "{label}: flat at the margin {}", margin.flat);
                        assert!(zero.gain <= 0.05 && zero.regression <= 0.05, "{label}: {zero:?}");
                    })
                })
                .collect();
            for h in handles {
                h.join().unwrap();
            }
        });
    }

    /// The plan's error-rate table (section 4), printed with --nocapture, checked loosely.
    #[test]
    fn error_rate_table() {
        let rows = [
            (0.005, 0.0),
            (0.005, -0.02),
            (0.005, 0.02),
            (0.009, 0.0),
            (0.009, -0.02),
            (0.009, 0.03),
            (0.014, 0.0),
            (0.014, -0.03),
            (0.02, 0.0),
            (0.009, -0.01),
        ];
        println!("sigma   effect  gain   regr   flat   undec  pairs");
        let out: Vec<_> = std::thread::scope(|sc| {
            let handles: Vec<_> = rows
                .into_iter()
                .map(|(sigma, effect)| {
                    sc.spawn(move || {
                        (
                            sigma,
                            effect,
                            simulate(Scenario::new(sigma, effect), RUNS, &format!("table/{sigma}/{effect}")),
                        )
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    let (sigma, effect, r) = h.join().unwrap();
                    println!(
                        "{:5.1}%  {:+5.1}%  {:5.1}% {:5.1}% {:5.1}% {:5.1}%  {:4.1}",
                        sigma * 100.0,
                        effect * 100.0,
                        r.gain * 100.0,
                        r.regression * 100.0,
                        r.flat * 100.0,
                        r.undecided * 100.0,
                        r.mean_pairs
                    );
                    r
                })
                .collect()
        });
        assert!(out[0].flat > 0.95 && out[1].regression > 0.99 && out[2].undecided < 0.01);
        assert!(out[3].flat > 0.8 && out[4].regression > 0.85 && out[5].undecided < 0.01);
        assert!(out[6].flat > 0.45 && out[7].regression > 0.95 && out[8].flat > 0.25);
        assert!(out[9].undecided > 0.8);
    }

    #[test]
    fn inboot_rule_decides_small_wins_in_two_or_three_pairs_without_boot_floor() {
        let rule = Rule::inboot(0.01, 0.05, 6).unwrap();
        assert_eq!((rule.min_pairs(), rule.max_pairs(), rule.boot_floor()), (2, 6, 0.0));
        // Tight in-boot 1.5 % win: decides Gain at 2 pairs.
        let d2 = [0.0148, 0.0152];
        let l2 = rule.sequential(&d2).expect("look at 2 pairs");
        assert_eq!((l2.summary.n, l2.decision), (2, Decision::Gain));
        // Slightly noisier 1.5 % win: decides Gain by 3 pairs.
        let d3 = [0.013, 0.016, 0.015];
        let l3 = rule.sequential(&d3).expect("look at 3 pairs");
        assert_eq!(l3.decision, Decision::Gain);
        // Shared_among works at min_pairs = 2.
        let shared = rule.shared_among(2).unwrap();
        assert_eq!(shared.min_pairs(), 2);
    }
}
