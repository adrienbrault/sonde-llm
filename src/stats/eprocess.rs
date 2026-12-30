//! Anytime-valid empirical-Bernstein betting e-processes for sequential early stopping.
//!
//! Implements the predictable plug-in betting martingale of Waudby-Smith & Ramdas (2024, "Estimating Means of Bounded
//! Random Variables by Betting") as used in anytime-valid LLM evaluation frameworks (BB-EDGE, SERPANT, E-valuator).
//!
//! For bounded observations $X_t \in [0, B]$ normalized to $Y_t = \min(X_t, B) / B \in [0, 1]$ and null boundary
//! $\tau = \theta / B \in (0, 1)$:
//! - [`Direction::Upper`] tests $H_0: \mathbb{E}[Y] \le \tau$ against $\mathbb{E}[Y] > \tau$ (early-stop `FAIL` when
//!   mean KL exceeds `--max-kl`). Capping $X_t$ above at $B$ is strictly conservative since $\min(X_t, B) \le X_t$.
//! - [`Direction::Lower`] tests $H_0: \mathbb{E}[Y] \ge \tau$ against $\mathbb{E}[Y] < \tau$ (early-stop `FAIL` when
//!   top-1 agreement falls below `--min-top1`, where $B = 1$ is exact).
//!
//! At every step $t$, the bet $\lambda_t$ depends strictly on past observations $Y_1, \dots, Y_{t-1}$ and satisfies
//! $1 + \lambda_t \Delta_t \ge 1 - c > 0$, making $E_t = \prod_{i=1}^t (1 + \lambda_i \Delta_i)$ a non-negative
//! supermartingale under $H_0$. By Ville's inequality, $\mathbb{P}_{H_0}(\exists t \ge 1: E_t \ge 1/\alpha) \le \alpha$
//! uniformly over all stopping times — zero peeking inflation, no Gaussian assumption, and no fixed horizon required.

/// Default anytime-valid Type-I error budget $\alpha$ for sequential early stopping.
pub const DEFAULT_ALPHA: f64 = 0.05;
/// Default minimum observations before an e-process may trigger early stopping.
pub const DEFAULT_MIN_ITEMS: usize = 3;
/// Maximum fraction of wealth risked per observation ($1 + \lambda_t \Delta_t \ge 1 - c = 0.25 > 0$).
const MAX_BET_FRACTION: f64 = 0.75;

/// Direction of the one-sided null hypothesis being tested.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    /// Rejects $H_0: \mu \le \theta$ when observations lie consistently above $\theta$ (e.g. mean KL > `--max-kl`).
    Upper,
    /// Rejects $H_0: \mu \ge \theta$ when observations lie consistently below $\theta$ (e.g. top-1 < `--min-top1`).
    Lower,
}

/// Predictable plug-in empirical-Bernstein betting e-process for bounded sequential observations.
#[derive(Debug, Clone)]
pub struct BettingEProcess {
    dir: Direction,
    threshold: f64,
    scale: f64,
    tau: f64,
    alpha: f64,
    min_samples: usize,
    population: Option<usize>,
    log_e: f64,
    n: usize,
    sum_y: f64,
    sum_sq_diff_tau: f64,
}

impl BettingEProcess {
    /// Create a new e-process testing `dir` against `threshold` on values normalized by `scale` (`0 < threshold < scale`).
    /// Returns `None` if parameters are invalid or non-finite.
    pub fn new(dir: Direction, threshold: f64, scale: f64, alpha: f64, min_samples: usize) -> Option<Self> {
        if !(threshold.is_finite()
            && scale.is_finite()
            && alpha.is_finite()
            && scale > 0.0
            && threshold > 0.0
            && threshold < scale
            && alpha > 0.0
            && alpha <= 0.5)
        {
            return None;
        }
        let tau = threshold / scale;
        Some(Self {
            dir,
            threshold,
            scale,
            tau,
            alpha,
            min_samples: min_samples.max(1),
            population: None,
            log_e: 0.0,
            n: 0,
            sum_y: 0.0,
            sum_sq_diff_tau: 0.0,
        })
    }

    /// Enable finite-population without-replacement (WoR) boundary updates for a corpus of `n` items sampled in
    /// random order (Waudby-Smith & Ramdas 2024, §5).
    pub fn with_population_size(mut self, n: usize) -> Self {
        self.population = (n > 0).then_some(n);
        self
    }

    /// Convenience constructor for `Direction::Upper` (e.g. per-item KL against `max_kl`), using a conservative
    /// normalization scale `max(1.0, 10 * max_kl)` so capping above never inflates false alarms.
    pub fn upper_kl(max_kl: f64, alpha: f64, min_samples: usize) -> Option<Self> {
        if !(max_kl.is_finite() && max_kl > 0.0) {
            return None;
        }
        let scale = (max_kl * 10.0).max(1.0);
        Self::new(Direction::Upper, max_kl, scale, alpha, min_samples)
    }

    /// Convenience constructor for `Direction::Lower` on rates in `[0, 1]` (e.g. per-item top-1 against `min_top1`).
    pub fn lower_rate(min_rate: f64, alpha: f64, min_samples: usize) -> Option<Self> {
        Self::new(Direction::Lower, min_rate, 1.0, alpha, min_samples)
    }

    /// Convenience constructor for `Direction::Upper` on bounded rates in `[0, 1]` (e.g. per-item TV against `max_tv`).
    pub fn upper_rate(max_rate: f64, alpha: f64, min_samples: usize) -> Option<Self> {
        Self::new(Direction::Upper, max_rate, 1.0, alpha, min_samples)
    }

    /// Incorporate the next observation `x`, returning the updated e-value $E_t$.
    /// Non-finite inputs are ignored without changing wealth.
    pub fn observe(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.e_value();
        }
        let y = (x / self.scale).clamp(0.0, 1.0);
        self.observe_unit(y)
    }

    /// Incorporate the next weighted observation `x` with item weight `weight` ($L_i / \bar{L}$) and corpus maximum
    /// weight `max_weight` ($\max_j L_j / \bar{L} \ge 1$). Maps to the centered Hájek variable
    /// $Y_i = \tau + (w_i / w_{\max})(\text{clip}(x_i / S) - \tau) \in [0, 1]$, whose population mean satisfies
    /// $\bar{Y} \le \tau$ (for `Upper`) or $\bar{Y} \ge \tau$ (for `Lower`) iff the exact token-weighted corpus mean
    /// satisfies $H_0$, with zero spurious variance from unequal item lengths on the boundary null.
    pub fn observe_weighted(&mut self, x: f64, weight: f64, max_weight: f64) -> f64 {
        if !(x.is_finite() && weight.is_finite() && max_weight.is_finite() && weight >= 0.0 && max_weight > 0.0) {
            return self.e_value();
        }
        let y_raw = (x / self.scale).clamp(0.0, 1.0);
        let w_ratio = (weight / max_weight).clamp(0.0, 1.0);
        let y = (self.tau + w_ratio * (y_raw - self.tau)).clamp(0.0, 1.0);
        self.observe_unit(y)
    }

    fn current_tau(&self) -> f64 {
        match self.population {
            Some(pop) if self.n < pop => {
                let rem = (pop - self.n) as f64;
                (pop as f64 * self.tau - self.sum_y) / rem
            }
            _ => self.tau,
        }
    }

    fn observe_unit(&mut self, y: f64) -> f64 {
        let tau_t = self.current_tau();
        let impossible = match self.dir {
            Direction::Upper => tau_t < -1e-12,
            Direction::Lower => tau_t > 1.0 + 1e-12,
        };
        if impossible {
            self.log_e = 700.0;
            self.n += 1;
            self.sum_y += y;
            let d = y - self.tau;
            self.sum_sq_diff_tau += d * d;
            return self.e_value();
        }

        // Predictable Kelly / empirical-Bernstein bet computed strictly from past observations 0..self.n.
        let lam = self.predictable_lambda(tau_t);
        let diff = match self.dir {
            Direction::Upper => y - tau_t,
            Direction::Lower => tau_t - y,
        };
        let factor = (1.0 + lam * diff).max(1e-12);
        self.log_e += factor.ln();

        // Update running summaries AFTER scoring this observation so the next step remains predictable.
        self.n += 1;
        self.sum_y += y;
        let d = y - self.tau;
        self.sum_sq_diff_tau += d * d;
        self.e_value()
    }

    fn predictable_lambda(&self, tau_t: f64) -> f64 {
        if self.n == 0 || !(tau_t > 0.0 && tau_t < 1.0) {
            return 0.0;
        }
        // Prior-regularized predictable mean and second moment around `tau`.
        let nf = self.n as f64;
        let mu_hat = (self.tau + self.sum_y) / (nf + 1.0);
        let prior_var = (0.04 * self.tau * (1.0 - self.tau)).max(1e-6);
        let v_hat = (prior_var + self.sum_sq_diff_tau) / (nf + 1.0);
        match self.dir {
            Direction::Upper => {
                let raw = (mu_hat - tau_t) / v_hat;
                raw.clamp(0.0, MAX_BET_FRACTION / tau_t)
            }
            Direction::Lower => {
                let raw = (tau_t - mu_hat) / v_hat;
                raw.clamp(0.0, MAX_BET_FRACTION / (1.0 - tau_t))
            }
        }
    }

    /// Current e-value $E_t = \exp(\log E_t)$.
    pub fn e_value(&self) -> f64 {
        self.log_e.min(700.0).exp()
    }

    /// Rejection threshold $1 / \alpha$.
    pub fn rejection_level(&self) -> f64 {
        1.0 / self.alpha
    }

    /// Number of observations incorporated so far.
    pub fn samples(&self) -> usize {
        self.n
    }

    /// Null threshold $\theta$ in original units.
    pub fn threshold(&self) -> f64 {
        self.threshold
    }

    /// Configured Type-I error budget $\alpha$.
    pub fn alpha(&self) -> f64 {
        self.alpha
    }

    /// `true` once `samples >= min_samples` and $E_t \ge 1 / \alpha$.
    pub fn rejected(&self) -> bool {
        self.n >= self.min_samples && self.log_e >= (1.0 / self.alpha).ln()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Simple deterministic SplitMix64 PRNG so statistical calibration tests need zero extra dependencies.
    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^ (z >> 31)
        }
        fn uniform(&mut self) -> f64 {
            (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
        }
    }

    #[test]
    fn upper_eprocess_controls_anytime_type1_error_under_null() {
        let mut rng = Rng(0x50de_e001);
        let alpha = 0.05;
        let max_kl = 0.05;
        let trials = 10_000;
        let mut false_alarms = 0usize;

        // Worst-case skewed null: 90% small KL (0.01) and 10% spikes (0.41) -> exact mean = 0.05 = max_kl!
        for _ in 0..trials {
            let mut ep = BettingEProcess::upper_kl(max_kl, alpha, 3).unwrap();
            for _ in 0..24 {
                let x = if rng.uniform() < 0.10 { 0.41 } else { 0.01 };
                ep.observe(x);
                if ep.rejected() {
                    false_alarms += 1;
                    break;
                }
            }
        }
        let fp_rate = false_alarms as f64 / trials as f64;
        assert!(fp_rate <= alpha + 0.005, "anytime false-alarm rate {fp_rate:.4} exceeded alpha={alpha}");
    }

    #[test]
    fn lower_eprocess_controls_anytime_type1_error_under_null() {
        let mut rng = Rng(0x50de_e002);
        let alpha = 0.05;
        let min_top1 = 0.90;
        let trials = 10_000;
        let mut false_alarms = 0usize;

        // Boundary null with exact mean = 0.90 (50% 0.85, 50% 0.95).
        for _ in 0..trials {
            let mut ep = BettingEProcess::lower_rate(min_top1, alpha, 3).unwrap();
            for _ in 0..24 {
                let x = if rng.uniform() < 0.50 { 0.85 } else { 0.95 };
                ep.observe(x);
                if ep.rejected() {
                    false_alarms += 1;
                    break;
                }
            }
        }
        let fp_rate = false_alarms as f64 / trials as f64;
        assert!(fp_rate <= alpha + 0.005, "anytime false-alarm rate {fp_rate:.4} exceeded alpha={alpha}");
    }

    #[test]
    fn eprocess_stops_early_on_clear_kl_or_top1_failure() {
        let mut ep_kl = BettingEProcess::upper_kl(0.05, 0.05, 3).unwrap();
        let mut stop_at = None;
        for (i, &kl) in [0.18, 0.21, 0.19, 0.22, 0.20, 0.17, 0.24, 0.19].iter().enumerate() {
            ep_kl.observe(kl);
            if ep_kl.rejected() {
                stop_at = Some(i + 1);
                break;
            }
        }
        let step = stop_at.expect("clearly broken KL should trigger early stop");
        assert!(step <= 6, "expected early stop within 6 items, stopped at {step}");

        let mut ep_t1 = BettingEProcess::lower_rate(0.95, 0.05, 3).unwrap();
        let mut stop_t1 = None;
        for (i, &t1) in [0.72, 0.68, 0.75, 0.70, 0.71, 0.69].iter().enumerate() {
            ep_t1.observe(t1);
            if ep_t1.rejected() {
                stop_t1 = Some(i + 1);
                break;
            }
        }
        let step_t1 = stop_t1.expect("clearly broken top-1 should trigger early stop");
        assert!(step_t1 <= 6, "expected top-1 early stop within 6 items, stopped at {step_t1}");
    }

    #[test]
    fn weighted_wor_eprocess_controls_type1_on_heterogeneous_unequal_length_corpus() {
        // 14 short noisy items (200 tokens, KL=0.095) + 2 long clean items (2800 tokens, KL=0.0275):
        // total tokens = 8400, avg_len = 525, exact token-weighted mean KL = (14*200*0.095 + 2*2800*0.0275) / 8400 = 0.05 = max_kl!
        let mut items: Vec<(f64, f64)> = vec![(0.095, 200.0); 14];
        items.extend(vec![(0.0275, 2800.0); 2]);
        let n = items.len();
        let avg_len = items.iter().map(|(_, l)| *l).sum::<f64>() / n as f64;
        let max_w = items.iter().map(|(_, l)| *l / avg_len).fold(1.0_f64, f64::max);
        let alpha = 0.05;
        let max_kl = 0.05;
        let trials = 5_000;
        let mut rng = Rng(0x50de_e003);
        let mut false_alarms = 0usize;

        for _ in 0..trials {
            let mut order: Vec<usize> = (0..n).collect();
            for i in (1..n).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                order.swap(i, j);
            }
            let mut ep = BettingEProcess::upper_kl(max_kl, alpha, 3).unwrap().with_population_size(n);
            for &idx in &order {
                let (kl, len) = items[idx];
                ep.observe_weighted(kl, len / avg_len, max_w);
                if ep.rejected() {
                    false_alarms += 1;
                    break;
                }
            }
        }
        let fp_rate = false_alarms as f64 / trials as f64;
        assert!(fp_rate <= alpha + 0.01, "weighted WoR false-alarm rate {fp_rate:.4} exceeded alpha={alpha}");
    }
}
