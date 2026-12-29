//! Small, explicit statistics (no interpolation surprises), paired sequential rules ([`rule`]), and G-theory
//! benchmark reliability & signal-informed item selection ([`gtheory`]).

pub mod eprocess;
pub mod gtheory;
pub mod rule;

pub fn median(xs: &[f64]) -> Option<f64> {
    let mut v: Vec<f64> = xs.iter().copied().filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return None;
    }
    v.sort_by(f64::total_cmp);
    let n = v.len();
    Some(if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 })
}

/// Nearest-rank percentile on `round(q * (n - 1))`, q in [0, 1].
pub fn percentile(xs: &[f64], q: f64) -> Option<f64> {
    if !q.is_finite() {
        return None;
    }
    let mut v: Vec<f64> = xs.iter().copied().filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return None;
    }
    v.sort_by(f64::total_cmp);
    let i = (q.clamp(0.0, 1.0) * (v.len() - 1) as f64).round() as usize;
    Some(v[i])
}

pub fn mean(xs: &[f64]) -> Option<f64> {
    if xs.is_empty() || xs.iter().any(|x| !x.is_finite()) {
        return None;
    }
    Some(xs.iter().sum::<f64>() / xs.len() as f64)
}

/// Sample standard deviation.
pub fn stdev(xs: &[f64]) -> Option<f64> {
    if xs.len() < 2 || xs.iter().any(|x| !x.is_finite()) {
        return None;
    }
    let m = mean(xs)?;
    Some((xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (xs.len() - 1) as f64).sqrt())
}

/// Relative standard error of the mean (stdev / mean / sqrt(n)): how far the mean of these samples may sit from the
/// true one, as a fraction of it.
pub fn rse(xs: &[f64]) -> Option<f64> {
    cv(xs).map(|c| c.abs() / (xs.len() as f64).sqrt())
}

/// Returns `Some(rse)` once `samples.len() >= min_samples.max(2)` and `rse(samples) <= target_rse`.
pub fn rse_met(samples: &[f64], target_rse: f64, min_samples: usize) -> Option<f64> {
    if !(target_rse.is_finite() && target_rse > 0.0) || samples.len() < min_samples.max(2) {
        return None;
    }
    let r = rse(samples)?;
    (r.is_finite() && r <= target_rse).then_some(r)
}

/// Coefficient of variation (stdev / mean).
pub fn cv(xs: &[f64]) -> Option<f64> {
    let m = mean(xs)?;
    (m != 0.0).then(|| stdev(xs).map(|s| s / m)).flatten()
}

/// Lag-1 autocorrelation: the lagged cross-products around the mean over the total sum of squares. None under three
/// values or without spread.
pub fn lag1_autocorrelation(xs: &[f64]) -> Option<f64> {
    if xs.len() < 3 || xs.iter().any(|x| !x.is_finite()) {
        return None;
    }
    let m = mean(xs)?;
    let ss: f64 = xs.iter().map(|x| (x - m).powi(2)).sum();
    (ss > 0.0).then(|| xs.windows(2).map(|w| (w[0] - m) * (w[1] - m)).sum::<f64>() / ss)
}

/// Whether paired differences are credibly above zero: a one-sided Student t test at 5 %. None under two values.
pub fn credibly_positive(d: &[f64]) -> Option<bool> {
    let (m, s) = (mean(d)?, stdev(d)?);
    if s == 0.0 {
        return Some(m > 0.0);
    }
    let (t, se) = (t95(d.len())?, s / (d.len() as f64).sqrt());
    Some(m / se > t)
}

/// The one-sided 95 % Student-t critical value for `n` samples; None under two.
fn t95(n: usize) -> Option<f64> {
    let df = n.checked_sub(1).filter(|df| *df > 0)? as f64;
    let t = statrs::distribution::StudentsT::new(0.0, 1.0, df).ok()?;
    Some(statrs::distribution::ContinuousCDF::inverse_cdf(&t, 0.95))
}

/// The one-sided 95 % lower confidence bound of the mean: `mean − t·sd/√n`, the statistic
/// [`credibly_positive`] tests against zero. None under two values; with no spread it is the mean.
pub fn credible_lower(d: &[f64]) -> Option<f64> {
    let (m, s) = (mean(d)?, stdev(d)?);
    Some(if s == 0.0 { m } else { m - t95(d.len())? * s / (d.len() as f64).sqrt() })
}

/// The one-sided 95 % upper confidence bound of the mean: the same half-width as [`credible_lower`].
pub fn credible_upper(d: &[f64]) -> Option<f64> {
    let (m, s) = (mean(d)?, stdev(d)?);
    Some(if s == 0.0 { m } else { m + t95(d.len())? * s / (d.len() as f64).sqrt() })
}

/// One-sided 95 % normal quantile.
const Z95: f64 = 1.644_853_626_951_472_2;

/// Exact one-sided Binomial(n, 0.5) upper tail P(X >= k).
fn binom_upper_tail_half(n: u32, k: u32) -> f64 {
    if k == 0 {
        return 1.0;
    }
    if k > n {
        return 0.0;
    }
    let mut coeff = 1.0_f64;
    let mut sum = 0.0_f64;
    for i in 0..=n {
        if i >= k {
            sum += coeff;
        }
        coeff = coeff * f64::from(n - i) / f64::from(i + 1);
    }
    sum * 0.5_f64.powi(n as i32)
}

/// Whether a `candidate` count exceeds a `base` count by more than chance, one-sided at 5 %. Under equal rates their
/// difference has a variance of at most `dispersion` × their sum when each event adds at most `dispersion` to a count
/// (a compound Poisson count: one engine stall is one stall gap per stream). For small effective counts (n <= 64) the
/// exact conditional Binomial(n, 0.5) upper tail guards against normal-approximation false positives such as (3, 0).
pub fn count_excess(candidate: f64, base: f64, dispersion: f64) -> bool {
    if !candidate.is_finite() || !base.is_finite() || !dispersion.is_finite() || candidate < 0.0 || base < 0.0 {
        return false;
    }
    if candidate <= base {
        return false;
    }
    let disp = dispersion.max(1.0);
    let kc = (candidate / disp).floor();
    let kb = (base / disp).ceil();
    if kc + kb <= 64.0 {
        return binom_upper_tail_half((kc + kb) as u32, kc as u32) <= 0.05;
    }
    candidate - base > Z95 * (disp * (candidate + base)).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basics() {
        assert_eq!(median(&[3.0, 1.0, 2.0]), Some(2.0));
        assert_eq!(median(&[1.0, 2.0, 3.0, 4.0]), Some(2.5));
        assert_eq!(percentile(&[1.0, 2.0, 3.0, 4.0, 5.0], 0.9), Some(5.0));
        assert_eq!(median(&[]), None);
        assert!(cv(&[1.0, 1.0]).unwrap().abs() < 1e-12);
        // Sample stdev sqrt(4/3) around a mean of 10, over sqrt(4) samples.
        let r = rse(&[9.0, 11.0, 9.0, 11.0]).unwrap();
        assert!((r - (4.0f64 / 3.0).sqrt() / 10.0 / 2.0).abs() < 1e-12, "{r}");
        assert_eq!(rse(&[5.0]), None);
    }

    #[test]
    fn lag1_autocorrelation_signs() {
        // Alternating values are perfectly anti-correlated at lag 1 (up to the estimator's (n-1)/n shrinkage).
        let alt = lag1_autocorrelation(&[1.0, -1.0, 1.0, -1.0]).unwrap();
        assert!((alt + 0.75).abs() < 1e-12, "{alt}");
        // A trend is positively correlated.
        assert!(lag1_autocorrelation(&[1.0, 2.0, 3.0, 4.0, 5.0]).unwrap() > 0.3);
        assert_eq!(lag1_autocorrelation(&[1.0, 2.0]), None);
        assert_eq!(lag1_autocorrelation(&[2.0, 2.0, 2.0]), None);
    }

    #[test]
    fn credibly_positive_is_a_one_sided_t_test() {
        // t = 1 / (1 / √3) = 1.73 against t(0.95, 2) = 2.92; then 2 / (0.82 / √4) = 4.9 against t(0.95, 3) = 2.35.
        assert_eq!(credibly_positive(&[0.0, 1.0, 2.0]), Some(false));
        assert_eq!(credibly_positive(&[1.0, 2.0, 3.0, 2.0]), Some(true));
        assert_eq!(credibly_positive(&[1.0; 4]), Some(true));
        assert_eq!(credibly_positive(&[0.0; 4]), Some(false));
        assert_eq!(credibly_positive(&[1.0]), None);
    }

    #[test]
    fn credible_bounds_share_the_one_sided_t() {
        // mean 2, sd 1 over 3 values: t(0.95, 2) = 2.92, so the half-width is 2.92/√3.
        let lower = credible_lower(&[1.0, 2.0, 3.0]).unwrap();
        let upper = credible_upper(&[1.0, 2.0, 3.0]).unwrap();
        assert!((lower - (2.0 - 2.919_985_8 / 3.0f64.sqrt())).abs() < 1e-6, "{lower}");
        assert!((upper - (2.0 + 2.919_985_8 / 3.0f64.sqrt())).abs() < 1e-6, "{upper}");
        // The lower bound is exactly the boundary `credibly_positive` tests against zero.
        assert_eq!(lower > 0.0, credibly_positive(&[1.0, 2.0, 3.0]).unwrap());
        // No spread: both bounds are the mean; under two values there is no bound.
        assert_eq!(credible_lower(&[1.0; 4]), Some(1.0));
        assert_eq!(credible_upper(&[1.0; 4]), Some(1.0));
        assert_eq!(credible_lower(&[1.0]), None);
        assert_eq!(credible_upper(&[]), None);
    }

    #[test]
    fn count_excess_needs_more_than_chance() {
        // Exact conditional Binomial: P(Bin(3, 0.5) >= 3) = 0.125 and P(Bin(4, 0.5) >= 4) = 0.0625 > 0.05; 5 vs 0 is 0.03125.
        assert!(!count_excess(1.0, 0.0, 1.0));
        assert!(!count_excess(3.0, 0.0, 1.0));
        assert!(!count_excess(4.0, 0.0, 1.0));
        assert!(count_excess(5.0, 0.0, 1.0));
        assert!(!count_excess(12.0, 0.0, 4.0));
        assert!(count_excess(20.0, 0.0, 4.0));
        assert!(!count_excess(34.0, 24.0, 1.0) && count_excess(40.0, 24.0, 1.0));
        assert!(!count_excess(0.0, 5.0, 1.0));
    }

    #[test]
    fn rse_met_checks_minimum_samples_and_precision_target() {
        assert_eq!(rse_met(&[100.0], 0.01, 2), None);
        assert!(rse_met(&[100.0, 100.4], 0.005, 2).is_some());
        assert_eq!(rse_met(&[100.0, 110.0], 0.005, 2), None);
        assert_eq!(rse_met(&[100.0, 100.0], 0.0, 2), None);
    }
}
