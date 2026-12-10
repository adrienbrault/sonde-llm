//! `sonde-llm/legacy-pair/v1`: a hand-written summary of a paired comparison a driver other than `measure` ran. It is
//! descriptive evidence only: its drift blocks a plan, its ratios are shown, and it prices nothing.

use std::collections::{BTreeMap, BTreeSet};

use serde::Deserialize;
use serde_json::{Map, Value};

use super::evidence::Observed;
use super::{Fault, Layout, NO_INTERVAL, PlanInputs, fault, round6};
use crate::stats::rule::{Faster, speed_log_ratio};

pub const LEGACY_PAIR_SCHEMA: &str = "sonde-llm/legacy-pair/v1";

/// Written by hand, so an unknown field is refused.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct LegacyPair {
    #[serde(rename = "schema")]
    _schema: String,
    base: String,
    candidate: String,
    design: Layout,
    /// `frozen`: both arms resent one recorded history; `own`: each resent its own generation.
    history: String,
    sampler: Arms<Map<String, Value>>,
    shapes: Vec<LegacyShape>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Arms<T> {
    base: T,
    candidate: T,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct LegacyShape {
    id: String,
    requests: u64,
    prompts_equal: u64,
    generated_tokens: Arms<u64>,
    #[serde(default)]
    decode_tok_s_p50: Option<Arms<f64>>,
    #[serde(default)]
    ttft_s_p50: Option<Arms<f64>>,
}

/// The sampler keys a pair may declare: request parameters, so no free text from the file reaches a plan.
pub const SAMPLER_KEYS: [&str; 13] = [
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "typical_p",
    "seed",
    "max_tokens",
    "max_completion_tokens",
    "min_tokens",
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
    "ignore_eos",
];

/// The schema's own field names: the only text from a refused file a refusal may name.
const FIELDS: [&str; 13] = [
    "schema",
    "base",
    "candidate",
    "design",
    "history",
    "sampler",
    "shapes",
    "id",
    "requests",
    "prompts_equal",
    "generated_tokens",
    "decode_tok_s_p50",
    "ttft_s_p50",
];

/// Where serde stopped and what kind of fault it met, with a missing field named only when the schema names it:
/// serde's own message quotes the file (an unknown field, a variant, a value), so it is never passed on.
fn refusal(e: &serde_json::Error) -> String {
    let what = match e.classify() {
        serde_json::error::Category::Data => "a field, variant or type outside the schema",
        _ => "malformed JSON",
    };
    let missing =
        e.to_string().strip_prefix("missing field `").and_then(|r| r.split_once('`').map(|(f, _)| f.to_string()));
    let missing =
        missing.filter(|f| FIELDS.contains(&f.as_str())).map_or(String::new(), |f| format!(" (missing `{f}`)"));
    format!("not a {LEGACY_PAIR_SCHEMA} pair at line {}, column {}: {what}{missing}", e.line(), e.column())
}

/// A legacy pair of this run's arms and the profile's shapes, or why it is refused. A refusal names positions and the
/// schema's own names, never the file's text.
pub(super) fn read(bytes: &[u8], i: &PlanInputs) -> Result<LegacyPair, String> {
    let p: LegacyPair = serde_json::from_slice(bytes).map_err(|e| refusal(&e))?;
    let arms = p.base == i.base && p.candidate == i.candidate && ["frozen", "own"].contains(&p.history.as_str());
    if !arms || p.shapes.iter().any(|s| s.prompts_equal > s.requests) {
        return Err("a legacy pair of other arms, another history, or more equal prompts than requests".into());
    }
    let shapes = &i.profile.bench.shapes;
    if let Some(k) = p.shapes.iter().position(|s| !shapes.iter().any(|x| x.id == s.id)) {
        return Err(format!("shapes[{k}].id is not a shape of the profile's bench.shapes"));
    }
    for (arm, sampler) in [("base", &p.sampler.base), ("candidate", &p.sampler.candidate)] {
        if sampler.keys().any(|k| !SAMPLER_KEYS.contains(&k.as_str())) {
            return Err(format!("sampler.{arm} names a key outside {}", SAMPLER_KEYS.join(", ")));
        }
    }
    Ok(p)
}

/// Sampler and history drift in declared legacy pairs, and their cross-boot limit.
pub(super) fn drift(pairs: &[LegacyPair], faults: &mut Vec<Fault>, limits: &mut BTreeSet<String>) {
    let mut keys = BTreeSet::new();
    for p in pairs {
        let (s, first) = (&p.sampler, &pairs[0].sampler);
        for (a, b) in [(&s.base, &s.candidate), (&s.base, &first.base), (&s.candidate, &first.candidate)] {
            keys.extend(a.keys().chain(b.keys()).filter(|k| a.get(*k) != b.get(*k)).cloned());
        }
        if p.design == Layout::OneBootPerArm {
            limits.insert(
                "legacy pairs ran one boot per arm in one order without a floor: boot order and cross-boot variance \
                 sit inside the arm difference"
                    .into(),
            );
        }
    }
    if !keys.is_empty() {
        let detail = "the declared samplers differ between the arms or between pairs of the same arms";
        faults.push(fault("sampler_drift", None, detail, keys.into_iter().collect()));
    }
    let mut drift: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for p in pairs {
        for s in &p.shapes {
            let gaps = [
                (p.history == "own", "each arm resent its own generation"),
                (s.prompts_equal < s.requests, "prompts differ after the first turn"),
                (s.generated_tokens.base != s.generated_tokens.candidate, "the arms completed different work"),
            ];
            drift.entry(&s.id).or_default().extend(gaps.iter().filter(|g| g.0).map(|g| g.1));
        }
    }
    for (shape, why) in drift.into_iter().filter(|(_, w)| !w.is_empty()) {
        let detail = format!("not fixed work: {}", why.into_iter().collect::<Vec<_>>().join("; "));
        faults.push(fault("history_drift", Some(shape), detail, Vec::new()));
    }
}

/// Each pair's p50 log ratios for one shape: descriptive, without an interval.
pub(super) fn observed(pairs: &[LegacyPair], shape: &str) -> Vec<Observed> {
    let r = |a: &Option<Arms<f64>>, f| a.as_ref().and_then(|a| speed_log_ratio(a.base, a.candidate, f)).map(round6);
    let of = |s: &LegacyShape| Observed {
        source: "legacy_pair",
        pairs: 1,
        decode_log_ratio: r(&s.decode_tok_s_p50, Faster::Higher),
        step_log_ratio: None,
        ttft_log_ratio: r(&s.ttft_s_p50, Faster::Lower),
        label: NO_INTERVAL,
    };
    pairs.iter().filter_map(|p| p.shapes.iter().find(|s| s.id == shape)).map(of).collect()
}
