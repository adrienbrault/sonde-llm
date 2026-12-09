//! `sonde-llm score`: a workload objective over completed paired `measure` blocks. It calls [`verdict::verdict`] once
//! for comparability, pairing, voids, the boot design and the PASS gate, then converts each paired shape's request time
//! into saved seconds per baseline request-hour with the exact shape-ID weights of a private `sonde-llm/workload/v1`
//! profile. It is a sibling of `verdict`, never a flag on it, and not a promotion gate.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const WORKLOAD_SCHEMA: &str = "sonde-llm/workload/v1";
pub const SCORE_SCHEMA: &str = "sonde-llm/workload-score/v1";

/// The profile's objective: save time outright, or hold a declared margin against baseline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Objective {
    Improvement,
    Rebase,
}

impl Objective {
    pub fn as_str(self) -> &'static str {
        match self {
            Objective::Improvement => "improvement",
            Objective::Rebase => "rebase",
        }
    }
}

/// A private workload profile: exact [`crate::schema::ShapeConfig::id`] keys, weighted in baseline model-request
/// seconds per baseline request-hour. At concurrency c one baseline hour holds more than 3600 request-seconds, so the
/// weights are not required to sum to 3600; coverage is over the profile's own total.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    pub schema: String,
    pub name: String,
    pub objective: Objective,
    /// Required and >= 0 for `rebase`; optional (and only validated when present) for `improvement`.
    #[serde(default)]
    pub margin_s_per_request_hour: Option<f64>,
    pub min_coverage: f64,
    /// Shape ID to baseline request-seconds per baseline request-hour. Every weight is finite and > 0.
    pub weights: BTreeMap<String, f64>,
}

impl Profile {
    /// The exact profile bytes, their sha256 and the parsed profile; an unreadable, non-UTF-8 or invalid profile is an
    /// error (exit 2), never a number.
    pub fn read(path: &Path) -> Result<(Profile, Vec<u8>, String), String> {
        let bytes = std::fs::read(path).map_err(|e| format!("--workload {}: {e}", path.display()))?;
        let text =
            std::str::from_utf8(&bytes).map_err(|e| format!("--workload {} is not UTF-8: {e}", path.display()))?;
        let profile: Profile = serde_json::from_str(text).map_err(|e| format!("--workload {}: {e}", path.display()))?;
        profile.validate().map_err(|e| format!("--workload {}: {e}", path.display()))?;
        let sha256 = format!("sha256:{}", hex::encode(Sha256::digest(&bytes)));
        Ok((profile, bytes, sha256))
    }

    /// The schema tag, a non-empty name, a non-empty weight map of finite positive weights with a positive total, a
    /// coverage fraction in [0, 1], and a margin: required and >= 0 for `rebase`, optional for `improvement`.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema != WORKLOAD_SCHEMA {
            return Err(format!("workload schema {:?}, expected {WORKLOAD_SCHEMA:?}", self.schema));
        }
        if self.name.trim().is_empty() {
            return Err("workload name must be non-empty".into());
        }
        if self.weights.is_empty() {
            return Err("workload weights must not be empty".into());
        }
        if let Some((id, _)) = self.weights.iter().find(|(id, _)| id.trim().is_empty()) {
            return Err(format!("workload weight id {id:?} must be non-empty"));
        }
        if let Some((id, w)) = self.weights.iter().find(|(_, w)| !(w.is_finite() && **w > 0.0)) {
            return Err(format!("workload weight {id:?} must be a finite number > 0, not {w}"));
        }
        let total = self.total_weight();
        if !(total.is_finite() && total > 0.0) {
            return Err("the workload weights must have a positive finite total".into());
        }
        if !(self.min_coverage.is_finite() && (0.0..=1.0).contains(&self.min_coverage)) {
            return Err(format!("workload min_coverage must be in [0, 1], not {}", self.min_coverage));
        }
        match (self.objective, self.margin_s_per_request_hour) {
            (Objective::Improvement, Some(m)) if !(m.is_finite() && m >= 0.0) => {
                return Err(format!("workload margin_s_per_request_hour must be finite and >= 0, not {m}"));
            }
            (Objective::Improvement, _) => {}
            (Objective::Rebase, Some(m)) if m.is_finite() && m >= 0.0 => {}
            (Objective::Rebase, Some(m)) => {
                return Err(format!("workload margin_s_per_request_hour must be finite and >= 0, not {m}"));
            }
            (Objective::Rebase, None) => {
                return Err("a rebase workload needs margin_s_per_request_hour".into());
            }
        }
        Ok(())
    }

    pub fn total_weight(&self) -> f64 {
        self.weights.values().sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile(objective: Objective, margin: Option<f64>) -> Profile {
        Profile {
            schema: WORKLOAD_SCHEMA.into(),
            name: "synthetic".into(),
            objective,
            margin_s_per_request_hour: margin,
            min_coverage: 0.8,
            weights: BTreeMap::from([("code@c1".into(), 120.0), ("code@c4".into(), 900.0)]),
        }
    }

    #[test]
    fn a_workload_profile_is_exact_and_positive() {
        let p = profile(Objective::Improvement, None);
        p.validate().unwrap();
        assert_eq!(p.total_weight(), 1020.0);
        // At concurrency 4 an hour holds more than 3600 request-seconds: coverage is over this total, never 3600.
        assert_ne!(p.total_weight(), 3600.0);

        let mut wrong = p.clone();
        wrong.schema = "sonde-llm/workload/v2".into();
        assert!(wrong.validate().unwrap_err().contains("schema"));

        let mut empty = p.clone();
        empty.weights.clear();
        assert!(empty.validate().unwrap_err().contains("must not be empty"));

        for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
            let mut w = p.clone();
            w.weights.insert("code@c8".into(), bad);
            assert!(w.validate().is_err(), "{bad}");
        }

        let mut coverage = p.clone();
        coverage.min_coverage = 1.5;
        assert!(coverage.validate().unwrap_err().contains("min_coverage"));

        let mut improvement_margin = p.clone();
        improvement_margin.margin_s_per_request_hour = Some(-0.5);
        assert!(improvement_margin.validate().is_err());
    }

    #[test]
    fn rebase_needs_a_non_negative_margin() {
        profile(Objective::Rebase, None).validate().unwrap_err();
        profile(Objective::Rebase, Some(-0.1)).validate().unwrap_err();
        profile(Objective::Rebase, Some(0.0)).validate().unwrap();
        profile(Objective::Rebase, Some(12.5)).validate().unwrap();
    }
}
