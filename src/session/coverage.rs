//! `session coverage` (docs/session-coverage.md): what a set of patches would save of a workload's model-request time,
//! from its baseline decode seconds per stratum, the engine's step rows per stratum and per-step savings. Every decode
//! second lands in exactly one class, `unchanged` or an uncovered reason; every saved second is measured or modeled,
//! with the labels it rests on. Offline, and every input and output is private.

use std::collections::{BTreeMap, BTreeSet};

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::bench::round6;
use crate::bench::score::sha256_bytes;

pub const STRATA_SCHEMA: &str = "sonde-llm/workload-strata/v1";
pub const COVERAGE_SCHEMA: &str = "sonde-llm/engine-coverage/v1";
pub const PATCHES_SCHEMA: &str = "sonde-llm/coverage-patches/v1";
pub const REPORT_SCHEMA: &str = "sonde-llm/coverage-report/v1";
/// Two sums of seconds agree within this share of the larger: a converter's float sums never match to the bit.
const REL_TOL: f64 = 1e-9;
/// Subsets grow as 2^n - 1.
const MAX_PATCHES: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    SessionWeights,
    /// Written by a private converter: never measured.
    External,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BusyRule {
    #[serde(rename = "sum_of_pool_unions/v1")]
    SumOfPoolUnions,
    #[serde(rename = "single_union/v1")]
    SingleUnion,
}

/// What a converter or an adapter declares it assumed; any one makes the seconds it touches modeled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Assumption {
    StratumSplitByMarginal,
    MixedStepsAsDecode,
    DecodeTimeAsSteps,
}

impl Assumption {
    fn name(self) -> &'static str {
        ["stratum_split_by_marginal", "mixed_steps_as_decode", "decode_time_as_steps"][self as usize]
    }
}

/// `sonde-llm/workload-strata/v1`: baseline decode seconds per stratum, the turns left out of every stratum and the
/// denominators, which count those turns' known seconds too.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Strata {
    pub schema: String,
    pub source: Source,
    /// The workload the strata come from: for `session weights`, the corpus bytes' sha256.
    pub workload_sha256: String,
    pub map_sha256: String,
    pub baseline: Baseline,
    pub busy_rule: BusyRule,
    pub denominators: Denominators,
    pub strata: BTreeMap<String, StratumSeconds>,
    /// Per reason: turns in no stratum; decode seconds are known for `timed_turns` of them only.
    #[serde(default)]
    pub uncovered: BTreeMap<String, UncoveredTurns>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Baseline {
    pub image_digest: String,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Denominators {
    pub request_s: f64,
    pub decode_s: f64,
    pub busy_s: f64,
    pub clock_span_s: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StratumSeconds {
    pub measured_s: f64,
    pub modeled_s: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub assumptions: Vec<Assumption>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UncoveredTurns {
    pub turns: u64,
    pub timed_turns: u64,
    pub decode_s: f64,
}

/// `sonde-llm/engine-coverage/v1`, the adapter's file: what the engine ran, per stratum.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Coverage {
    pub schema: String,
    pub map_sha256: String,
    pub baseline: Baseline,
    /// The fewest observed engine steps (request-steps ÷ b over the stratum-selected rows) a sample needs; at least 1.
    /// Exact under a proxy; for a non-proxy stratum an engine-step equivalent.
    pub min_samples: u64,
    /// Must hold `b`, at least 1 on every row.
    pub attrs: Vec<String>,
    pub samples: BTreeMap<String, Sample>,
    pub strata: BTreeMap<String, CoverageStratum>,
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Provenance {
    Counter,
    Log,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sample {
    pub provenance: Provenance,
    /// The strata's `workload_sha256`, or null when sampled off the workload.
    pub observed_on: Option<String>,
    pub rows: Vec<Row>,
    #[serde(default)]
    pub assumptions: Vec<Assumption>,
}

pub type Attrs = BTreeMap<String, u64>;

/// `steps` are request-steps: a step at batch b counts b, and `attrs` hold that b.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Row {
    pub attrs: Attrs,
    pub steps: f64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoverageStratum {
    /// Present exactly when the stratum is a proxy: its rows are a sample's rows at this b.
    #[serde(default)]
    pub b: Option<u64>,
    /// In order of preference.
    pub samples: Vec<String>,
    #[serde(default)]
    pub step_ms: Vec<StepMs>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StepMs {
    pub attrs: Attrs,
    pub ms: f64,
    pub basis: Basis,
}

/// A receipt's sha256, declared and not read; or a model's name.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Basis {
    Measured(String),
    Modeled(String),
}

/// `sonde-llm/coverage-patches/v1`: classes keyed by the patches they require, over one step attribute.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Patches {
    pub schema: String,
    pub baseline: Baseline,
    pub patches: Vec<String>,
    pub attr: String,
    pub unchanged: Vec<u64>,
    pub classes: Vec<Class>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Class {
    pub id: String,
    pub requires: Vec<String>,
    pub values: Vec<u64>,
    pub savings: Vec<Saving>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Saving {
    pub stratum: String,
    pub value: u64,
    pub ms: f64,
    pub basis: Basis,
}

/// What [`account`] gives: the private `sonde-llm/coverage-report/v1`, its status and any attribution fault.
pub struct Report {
    /// `measured` (exit 0) only with nothing uncovered, modeled or labelled; else `partial` (something uncovered) or
    /// `modeled` (exit 1).
    pub status: &'static str,
    /// Denominators first, then the partition of decode seconds, the savings, the labels and the strata.
    pub json: Value,
    /// The partition missed decode seconds: reported instead of written.
    pub identity_gap: Option<String>,
    /// Class and patch IDs in file order: the terminal names them by position only.
    pub classes: Vec<String>,
    pub patches: Vec<String>,
}

/// Unknown fields are refused. The error names a field, never a value: serde's text echoes values, IDs included, so
/// only its unknown or missing field's name is kept. The raw value keeps the written order.
fn parse<T: DeserializeOwned>(bytes: &[u8], what: &str, schema: &str) -> Result<(T, Value), String> {
    let v: serde_json::Value =
        serde_json::from_slice(bytes).map_err(|e| format!("the {what} file is not JSON: {e}"))?;
    if v["schema"] != schema {
        return Err(format!("the {what} file is not a {schema}"));
    }
    let t = serde_json::from_value(v.clone()).map_err(|e| {
        let e = e.to_string();
        let field = ["unknown field `", "missing field `"].iter().find_map(|p| {
            let name = e.strip_prefix(p)?.split('`').next()?;
            Some(format!("{p}{name}`"))
        });
        format!("the {what} file is refused: {}", field.as_deref().unwrap_or("a field missing or of the wrong type"))
    })?;
    Ok((t, v))
}

/// An entry's 1-based position among `field`'s entries as written: messages never name an ID.
fn nth(file: &Value, field: &str, key: &str) -> usize {
    file[field].as_object().and_then(|m| m.keys().position(|k| k == key)).map_or(0, |i| i + 1)
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= REL_TOL * a.abs().max(b.abs())
}

fn sha(x: &str) -> bool {
    x.len() > 7 && x.starts_with("sha256:")
}

fn basis_ok(b: &Basis) -> bool {
    match b {
        Basis::Measured(r) => sha(r),
        Basis::Modeled(m) => !m.is_empty(),
    }
}

/// The report, or an input error (exit 2) naming the file and field.
pub fn account(strata: &[u8], coverage: &[u8], patches: &[u8]) -> Result<Report, String> {
    let inputs = [("strata_sha256", strata), ("coverage_sha256", coverage), ("patches_sha256", patches)];
    let mut inputs: BTreeMap<&str, String> = inputs.into_iter().map(|(k, b)| (k, sha256_bytes(b))).collect();
    let ((s, sv), (c, cv), (p, _)): ((Strata, _), (Coverage, _), (Patches, _)) = (
        parse(strata, "strata", STRATA_SCHEMA)?,
        parse(coverage, "coverage", COVERAGE_SCHEMA)?,
        parse(patches, "patches", PATCHES_SCHEMA)?,
    );
    let fin = |x: f64| x.is_finite() && x >= 0.0;
    let d = s.denominators;
    if !sha(&s.workload_sha256) || !sha(&s.map_sha256) || !sha(&s.baseline.image_digest) {
        return Err("strata: workload_sha256, map_sha256 and baseline.image_digest must be sha256:<hex>".into());
    }
    if ![d.request_s, d.decode_s, d.busy_s, d.clock_span_s].into_iter().all(fin)
        || [d.request_s, d.busy_s, d.clock_span_s].contains(&0.0)
        || d.decode_s > d.request_s
    {
        return Err("strata.denominators: finite, request_s, busy_s and clock_span_s above 0, decode_s at most \
                    request_s"
            .into());
    }
    let bad_stratum = s.strata.iter().find(|(_, x)| !fin(x.measured_s) || !fin(x.modeled_s));
    let bad_turns = s
        .uncovered
        .iter()
        .find(|(_, u)| u.timed_turns > u.turns || !fin(u.decode_s) || (u.timed_turns == 0 && u.decode_s > 0.0));
    let bad = bad_stratum.map(|x| format!("stratum {}", nth(&sv, "strata", x.0)));
    if let Some(entry) = bad.or(bad_turns.map(|x| format!("uncovered entry {}", nth(&sv, "uncovered", x.0)))) {
        return Err(format!(
            "{entry} of the strata file: seconds must be finite and >= 0, timed turns at most its turns"
        ));
    }
    // The same sum, in the same order, as `session weights` writes decode_s.
    let sum = s.strata.values().map(|x| x.measured_s + x.modeled_s).sum::<f64>()
        + s.uncovered.values().map(|u| u.decode_s).sum::<f64>();
    if !close(sum, d.decode_s) {
        return Err("strata: the strata and uncovered turns do not sum to decode_s, to 1e-9 relative".into());
    }
    if c.baseline.image_digest != s.baseline.image_digest || p.baseline.image_digest != s.baseline.image_digest {
        return Err("coverage or patches: baseline.image_digest is not the strata's baseline".into());
    }
    if c.map_sha256 != s.map_sha256 {
        return Err("coverage: map_sha256 is not the strata's: its strata are other bins".into());
    }
    let attrs: BTreeSet<&str> = c.attrs.iter().map(String::as_str).collect();
    if c.min_samples == 0 || !attrs.contains("b") || attrs.len() != c.attrs.len() {
        return Err("coverage: min_samples at least 1, attrs unique and holding b".into());
    }
    let keys_ok = |a: &Attrs| a.keys().map(String::as_str).eq(attrs.iter().copied()) && a["b"] >= 1;
    for (id, x) in &c.samples {
        let at = nth(&cv, "samples", id);
        if x.observed_on.as_ref().is_some_and(|w| *w != s.workload_sha256) {
            return Err(format!("sample {at} of the coverage file was observed on another workload"));
        }
        if !x.rows.iter().all(|r| keys_ok(&r.attrs) && fin(r.steps)) {
            return Err(format!(
                "sample {at} of the coverage file: a row lacks the declared attrs, has b below 1 or steps not >= 0"
            ));
        }
    }
    for (key, x) in &c.strata {
        let mut seen = BTreeSet::new();
        let times_ok = x.step_ms.iter().all(|t| {
            keys_ok(&t.attrs) && t.ms.is_finite() && t.ms > 0.0 && basis_ok(&t.basis) && seen.insert(&t.attrs)
        });
        let problem = if !s.strata.contains_key(key) {
            "is not a stratum of the strata file"
        } else if x.b == Some(0) {
            "is a proxy with b below 1"
        } else if x.samples.iter().any(|id| !c.samples.contains_key(id)) {
            "names a sample the file does not hold"
        } else if !times_ok {
            "has a step time without the declared attrs, with b below 1, not above 0, repeated or with an invalid basis"
        } else {
            continue;
        };
        return Err(format!("stratum {} of the coverage file {problem}", nth(&cv, "strata", key)));
    }
    // `+` joins a subset's patch IDs into its key: an ID holding it would collide with a subset.
    if let Some(i) = p.patches.iter().position(|id| id.contains('+')) {
        return Err(format!("patch {} of the patches file: an ID holds no `+`, which joins subset keys", i + 1));
    }
    let mut ids = p.patches.clone();
    ids.sort();
    ids.dedup();
    if ids.is_empty() || ids.len() != p.patches.len() || ids.len() > MAX_PATCHES || !attrs.contains(p.attr.as_str()) {
        return Err(format!("patches: 1 to {MAX_PATCHES} unique patches, and attr one of the coverage attrs"));
    }
    // Each value of the class attribute to its one owner: a class, or None for `unchanged`.
    let mut owner: BTreeMap<u64, Option<usize>> = BTreeMap::new();
    let name = |o: Option<usize>| o.map_or("the unchanged list".into(), |i| format!("class {}", i + 1));
    let values = p.unchanged.iter().map(|&v| (v, None));
    let values =
        values.chain(p.classes.iter().enumerate().flat_map(|(i, k)| k.values.iter().map(move |&v| (v, Some(i)))));
    for (v, o) in values {
        if let Some(prev) = owner.insert(v, o) {
            let (a, b) = (name(prev), name(o));
            return Err(format!("{a} and {b} of the patches file hold the same value: a row would match both"));
        }
    }
    let (mut masks, mut savings) = (Vec::new(), Vec::new());
    for (at, k) in p.classes.iter().enumerate() {
        let bits: Option<Vec<usize>> = k.requires.iter().map(|r| ids.binary_search(r).ok()).collect();
        let mask = bits.map(|b| b.iter().fold(0u32, |m, i| m | 1 << i));
        let mask = mask.filter(|m| *m != 0 && m.count_ones() as usize == k.requires.len());
        let mut table = BTreeMap::new();
        let all_ok = k.savings.iter().enumerate().all(|(j, x)| {
            s.strata.contains_key(&x.stratum)
                && k.values.contains(&x.value)
                && x.ms.is_finite()
                && basis_ok(&x.basis)
                && table
                    .insert((x.stratum.as_str(), x.value), (x.ms, matches!(x.basis, Basis::Measured(_)), j))
                    .is_none()
        });
        let unique = p.classes.iter().filter(|o| o.id == k.id).count() == 1;
        let (Some(mask), true, true) = (mask, all_ok && !k.values.is_empty(), unique) else {
            return Err(format!(
                "class {} of the patches file: a unique ID, requires non-empty and among patches, values non-empty, and \
                 each saving on a stratum of the strata file, a value of the class, finite, once, with a valid basis",
                at + 1
            ));
        };
        masks.push(mask);
        savings.push(table);
    }
    inputs.insert("workload_sha256", s.workload_sha256.clone());
    inputs.insert("image_digest", s.baseline.image_digest.clone());

    // Per stratum: the first sample whose selected rows reach min_samples engine steps, each row's time share of the
    // stratum's seconds, its class by value, and the saving of the class rows.
    let n = p.classes.len();
    // An engine stratum's mix is its own only when no other stratum lists the same sample first.
    let mut firsts = BTreeMap::<&str, usize>::new();
    c.strata.values().filter_map(|x| x.samples.first()).for_each(|id| *firsts.entry(id).or_default() += 1);
    let (mut class_s, mut saved) = (vec![0.0; n], vec![[0.0, 0.0]; n]);
    let (mut unchanged, mut uncovered) = (0.0, BTreeMap::<&'static str, f64>::new());
    // Per label: the covered decode seconds and the saved seconds that rest on it.
    let mut labels_acc = BTreeMap::<&'static str, [f64; 2]>::new();
    let (mut no_gain, mut regressions, mut strata_out) = (BTreeSet::new(), BTreeSet::new(), BTreeMap::new());
    for (key, st) in &s.strata {
        let secs = st.measured_s + st.modeled_s;
        let mut out = json!({"decode_s": round6(secs), "uncovered": null, "sample": null, "labels": []});
        let picked = (|| -> Result<_, &'static str> {
            let x = c.strata.get(key).ok_or("no_coverage")?;
            if x.samples.is_empty() {
                return Err("no_sample");
            }
            let select = |id: &String| -> Vec<&Row> {
                let rows = c.samples[id].rows.iter();
                let mut rows: Vec<&Row> =
                    rows.filter(|r| r.steps > 0.0 && x.b.is_none_or(|b| r.attrs["b"] == b)).collect();
                // Sorted, so no sum depends on the order rows were written in.
                rows.sort_by(|a, b| a.attrs.cmp(&b.attrs).then(a.steps.total_cmp(&b.steps)));
                rows
            };
            // Observed engine steps: exact under a proxy, an equivalent where one step's requests span strata. Summed
            // per b before dividing, so whole steps stay whole.
            let steps = |rows: &Vec<&Row>| {
                let mut per_b: BTreeMap<u64, f64> = BTreeMap::new();
                rows.iter().for_each(|r| *per_b.entry(r.attrs["b"]).or_default() += r.steps);
                per_b.iter().map(|(b, n)| n / *b as f64).sum::<f64>()
            };
            let enough = |rows: &Vec<&Row>| steps(rows) >= c.min_samples as f64;
            let mut found = x.samples.iter().enumerate().map(|(i, id)| (i, id, select(id)));
            let (i, id, rows) = found.find(|f| enough(&f.2)).ok_or("sparse_sample")?;
            let timed = rows.iter().map(|r| x.step_ms.iter().find(|t| t.attrs == r.attrs).map(|t| (*r, t)));
            Ok((x, i, id, timed.collect::<Option<Vec<_>>>().ok_or("no_step_time")?))
        })();
        let (x, i, id, rows) = match picked {
            Ok(p) => p,
            Err(why) => {
                *uncovered.entry(why).or_default() += secs;
                out["uncovered"] = json!(why);
                strata_out.insert(key.clone(), out);
                continue;
            }
        };
        let sample = &c.samples[id];
        let mut labels: Vec<&'static str> =
            st.assumptions.iter().chain(&sample.assumptions).map(|a| a.name()).collect();
        labels.extend((s.source == Source::External).then_some("external_strata"));
        labels.extend(x.b.is_some().then_some("batch_from_client_overlap"));
        labels.extend(sample.observed_on.is_none().then_some("mix_sampled_off_workload"));
        labels.extend((i > 0).then_some("mix_borrowed"));
        let pooled = firsts.get(id.as_str()).is_some_and(|&f| f > usize::from(i == 0));
        labels.extend((x.b.is_none() && pooled).then_some("mix_pooled"));
        labels.extend(rows.iter().any(|(_, t)| matches!(t.basis, Basis::Modeled(_))).then_some("step_time_modeled"));
        labels.sort();
        labels.dedup();
        let total: f64 = rows.iter().map(|(r, t)| r.steps * t.ms).sum();
        let measured_frac = if secs > 0.0 { st.measured_s / secs } else { 0.0 };
        let mut covered = 0.0;
        for (r, t) in rows {
            let share = secs * r.steps * t.ms / total;
            let v = r.attrs[&p.attr];
            let (ci, saving) = match owner.get(&v) {
                None => (None, Err("unclassified")),
                Some(None) => (None, Ok(None)),
                Some(Some(ci)) => (Some(*ci), savings[*ci].get(&(key.as_str(), v)).map(Some).ok_or("no_saving")),
            };
            let saving = match saving {
                Err(why) => {
                    *uncovered.entry(why).or_default() += share;
                    continue;
                }
                Ok(saving) => saving,
            };
            covered += share;
            let (Some(ci), Some(&(ms, measured, j))) = (ci, saving) else {
                unchanged += share;
                continue;
            };
            if ms > t.ms {
                let at = format!("saving {} of class {} of the patches file", j + 1, ci + 1);
                return Err(format!("{at} is above the step time of a row it applies to"));
            }
            class_s[ci] += share;
            let gain = secs * r.steps * ms / total;
            let id = p.classes[ci].id.clone();
            if ms == 0.0 {
                no_gain.insert(id);
            } else if ms < 0.0 {
                regressions.insert(id);
            }
            let m = if labels.is_empty() && measured { gain * measured_frac } else { 0.0 };
            saved[ci] = [saved[ci][0] + m, saved[ci][1] + gain - m];
            let mut add = |l, d: f64, s: f64| {
                labels_acc.entry(l).or_insert([0.0; 2]).iter_mut().zip([d, s]).for_each(|(a, x)| *a += x)
            };
            labels.iter().for_each(|&l| add(l, 0.0, gain));
            if !measured {
                add("saving_modeled", share, gain);
            }
            if st.modeled_s > 0.0 {
                add("stratum_seconds_modeled", 0.0, gain * (1.0 - measured_frac));
            }
        }
        let mut add = |l, d: f64| labels_acc.entry(l).or_insert([0.0; 2])[0] += d;
        labels.iter().for_each(|&l| add(l, covered));
        if st.modeled_s > 0.0 && covered > 0.0 {
            add("stratum_seconds_modeled", covered * (1.0 - measured_frac));
        }
        (out["sample"], out["labels"]) = (json!(id), json!(labels));
        strata_out.insert(key.clone(), out);
    }
    if s.uncovered.values().any(|u| u.timed_turns > 0) {
        uncovered.insert("outside_strata", s.uncovered.values().map(|u| u.decode_s).sum());
    }
    let without: u64 = s.uncovered.values().map(|u| u.turns - u.timed_turns).sum();
    let uncovered_s: f64 = uncovered.values().sum();
    // Classes fold in ID order, so their order in the file never moves a sum.
    let mut by_id: Vec<usize> = (0..n).collect();
    by_id.sort_by_key(|&k| &p.classes[k].id);
    let parts = by_id.iter().map(|&k| class_s[k]).sum::<f64>() + unchanged + uncovered_s;
    let identity_gap = (!close(parts, d.decode_s))
        .then(|| "the partition misses decode_s by over 1e-9 relative: an attribution fault".into());
    let modeled = s.source == Source::External
        || saved.iter().any(|x| x[1] != 0.0)
        || labels_acc.values().any(|l| l[0] > 0.0 || l[1] != 0.0);
    let status = match (uncovered_s > 0.0 || s.uncovered.values().any(|u| u.turns > 0), modeled) {
        (true, _) => "partial",
        (false, true) => "modeled",
        (false, false) => "measured",
    };

    let pct = |x: f64, of: f64| round6(100.0 * x / of);
    let share = |x: f64| {
        let of_decode = (d.decode_s > 0.0).then(|| pct(x, d.decode_s));
        json!({"seconds": round6(x), "pct_of_decode_s": of_decode, "pct_of_request_s": pct(x, d.request_s)})
    };
    let figures = |x: f64| {
        json!({"saved_s": round6(x), "pct_of_request_s": pct(x, d.request_s),
            "s_per_3600_request_s": round6(3600.0 * x / d.request_s), "s_per_busy_hour": round6(3600.0 * x / d.busy_s),
            "s_per_clock_hour": round6(3600.0 * x / d.clock_span_s)})
    };
    let split = |[m, o]: [f64; 2]| json!({"measured": figures(m), "modeled": figures(o), "total": figures(m + o)});
    let sum_of = |mask: u32| {
        let held = by_id.iter().filter(|&&k| masks[k] & !mask == 0);
        held.fold([0.0, 0.0], |a, &k| [a[0] + saved[k][0], a[1] + saved[k][1]])
    };
    let full = (1u32 << ids.len()) - 1;
    let subsets: BTreeMap<String, Value> = (1..=full)
        .map(|m| {
            let name: Vec<&str> = (0..ids.len()).filter(|i| m & (1 << i) != 0).map(|i| ids[i].as_str()).collect();
            (name.join("+"), split(sum_of(m)))
        })
        .collect();
    let by_class =
        |f: &dyn Fn(usize) -> Value| (0..n).map(|k| (p.classes[k].id.clone(), f(k))).collect::<BTreeMap<_, _>>();
    let labels: BTreeMap<_, _> =
        labels_acc.iter().map(|(k, [d, s])| (*k, json!({"decode_s": round6(*d), "saved_s": round6(*s)}))).collect();
    let hours = |x: f64| round6(x / 3600.0);
    let outside = d.request_s - d.decode_s;
    let mut uncovered: BTreeMap<_, _> = uncovered.iter().map(|(k, x)| (*k, share(*x))).collect();
    if without > 0 {
        let row = json!({"seconds": null, "pct_of_decode_s": null, "pct_of_request_s": null, "turns": without});
        uncovered.insert("outside_strata_without_seconds", row);
    }
    let json = json!({
        "schema": REPORT_SCHEMA,
        "denominators": {"request_h": hours(d.request_s), "decode_h": hours(d.decode_s), "busy_h": hours(d.busy_s),
            "clock_span_h": hours(d.clock_span_s), "request_s": round6(d.request_s), "decode_s": round6(d.decode_s),
            "busy_s": round6(d.busy_s), "clock_span_s": round6(d.clock_span_s), "busy_rule": s.busy_rule,
            "turns_without_seconds": without},
        "status": status,
        "source": s.source,
        "inputs": inputs,
        "partition": {"classes": by_class(&|k| share(class_s[k])), "unchanged": share(unchanged),
            "uncovered": uncovered,
            "outside_decode": {"seconds": round6(outside), "pct_of_request_s": pct(outside, d.request_s)}},
        "savings": {"classes": by_class(&|k| split(saved[k])), "subsets": subsets, "total": split(sum_of(full))},
        "labels": labels,
        "no_gain": no_gain,
        "regressions": regressions,
        "uncovered_turns": s.uncovered,
        "strata": strata_out,
    });
    let classes = p.classes.into_iter().map(|k| k.id).collect();
    Ok(Report { status, json, identity_gap, classes, patches: p.patches })
}

impl Report {
    pub fn terminal(&self) -> String {
        let (j, d) = (&self.json, &self.json["denominators"]);
        let num = |v: &Value| v.as_f64().map_or("-".into(), |x| x.to_string());
        let mut out = format!(
            "session coverage: {}\ndenominators: request {} h, decode {} h, busy {} h ({}), clock span {} h; {} \
             uncovered turns without seconds\npartition of decode seconds (s, % of decode, % of request):\n",
            self.status,
            num(&d["request_h"]),
            num(&d["decode_h"]),
            num(&d["busy_h"]),
            d["busy_rule"].as_str().unwrap_or_default(),
            num(&d["clock_span_h"]),
            d["turns_without_seconds"]
        );
        let p = &j["partition"];
        // Classes and patches by their position in the patches file: their IDs stay in the report.
        let class = |id: &str| format!("class {}", self.classes.iter().position(|k| k == id).map_or(0, |i| i + 1));
        let rows = self.classes.iter().map(|id| (class(id), p["classes"][id].clone()));
        let rows = rows.chain([("unchanged".into(), p["unchanged"].clone())]);
        let uncovered = p["uncovered"].as_object().into_iter().flatten();
        let rows = rows.chain(uncovered.map(|(k, s)| (format!("uncovered.{k}"), s.clone())));
        for (name, s) in rows.chain([("outside_decode".into(), p["outside_decode"].clone())]) {
            let (secs, of_decode, of_request) = (&s["seconds"], &s["pct_of_decode_s"], &s["pct_of_request_s"]);
            let turns = s["turns"].as_u64().map_or(String::new(), |t| format!(", {t} turns"));
            out += &format!("  {name}: {} s, {} %, {} %{turns}\n", num(secs), num(of_decode), num(of_request));
        }
        let n = self.patches.len();
        let subsets = (1..1usize << n).map(|m| {
            let held: Vec<usize> = (0..n).filter(|i| m & 1 << i != 0).collect();
            let mut ids: Vec<&str> = held.iter().map(|&i| self.patches[i].as_str()).collect();
            ids.sort();
            let at: Vec<String> = held.iter().map(|i| (i + 1).to_string()).collect();
            (format!("patches {}", at.join("+")), &j["savings"]["subsets"][ids.join("+")])
        });
        for (name, s) in subsets.chain([("all patches".into(), &j["savings"]["total"])]) {
            let t = &s["total"];
            out += &format!(
                "saved, {name}: {} s = {} % of request time (measured {} %, modeled {} %); {} s per 3600 \
                 request-s, {} s per busy hour, {} s per clock hour\n",
                num(&t["saved_s"]),
                num(&t["pct_of_request_s"]),
                num(&s["measured"]["pct_of_request_s"]),
                num(&s["modeled"]["pct_of_request_s"]),
                num(&t["s_per_3600_request_s"]),
                num(&t["s_per_busy_hour"]),
                num(&t["s_per_clock_hour"])
            );
        }
        for (label, l) in j["labels"].as_object().into_iter().flatten() {
            out += &format!("label {label}: {} decode s, {} saved s\n", num(&l["decode_s"]), num(&l["saved_s"]));
        }
        let list = |v: &Value| {
            let ids = v.as_array().into_iter().flatten().filter_map(Value::as_str);
            ids.map(class).collect::<Vec<_>>().join(", ")
        };
        out + &format!("no gain: {}\nregressions: {}\n", list(&j["no_gain"]), list(&j["regressions"]))
    }
}
