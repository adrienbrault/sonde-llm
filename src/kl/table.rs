//! `sonde-llm kl table`: comparison reports across checkpoints, corpora and boots as one offline table. Every run
//! stays visible: an arm's boots, its boot spread, its per-category range and its count sit beside its mean, a single
//! run is marked as one, an arm measured on one corpus but not another is listed as missing, and reference repeats
//! (the reference compared with a rerun of itself) are controls whose KL is the floor the arms are read against. Only
//! runs measured against the same reference (identity, model, image, harness) on the same corpus at the same k are
//! ranked together, and two arms only when their runs separate them. A pure function of the files: no clock, and
//! everything sorts, so two runs over one tree give the same bytes, except on the raw tier, whose corpus hashes are
//! keyed under a salt drawn per table.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde::Serialize;
use sha2::{Digest, Sha256};

use super::{CategoryStats, Comparison, CorpusPreset, Harness, Producer, io, preset_sha256};
use crate::schema::{Status, ToolInfo};
use crate::session::{Tier, is_raw};

pub const TABLE_SCHEMA: &str = "sonde-llm/kl-table/v1";

const LEGEND: &str = "Mean KL is forward KL(P_ref ‖ P_cand) in nats; top-1 is the share of positions where both \
    sides agree on the most likely token. A side's identity is the checkpoint its record names, else its label as \
    `--arm` maps it, else its label; failing those, the reference's is its model and a candidate's its report's \
    path (its own arm, never a control). Runs are grouped by corpus, k and reference (identity, model, image and \
    harness: engine and execution path). A run whose candidate identity is the reference's is a control. Every other \
    run belongs to the arm of its identity, image, engine, engine version and execution path; the arm's mean KL is \
    the mean over its runs. Two harnesses match when their execution paths are equal and they do not name two \
    different engines. The floor is the highest KL among the controls whose harness matches the reference's; an \
    arm's same-harness floor, among the controls on its execution path and, if it names one, its engine. Adjacent \
    arms are ranked only when (1) if their harnesses differ at all (an unnamed engine against a named one \
    included), each whose harness does not match the reference's (both, when they name two different engines) has \
    a same-harness floor; (2) they are not both single runs; (3) their runs do not overlap; (4) the difference of \
    their means exceeds the widest of each multi-run arm's boot spread (max − min), the group's widest boot spread \
    when one is a single run, the spread of two or more controls whose harness matches each arm's, and the \
    same-harness floors of (1).";

/// `--arm NAME=LABEL[,LABEL...]`: runs whose label is listed belong to NAME, for reports whose records name no
/// checkpoint. A name none of whose labels occurs is listed as missing.
#[derive(Debug, Clone, Default)]
pub struct Arms {
    by_label: BTreeMap<String, String>,
    declared: Vec<String>,
}

impl Arms {
    pub fn parse(specs: &[String]) -> Result<Arms, String> {
        let mut a = Arms::default();
        for spec in specs {
            let bad = |why: &str| format!("--arm {spec:?}: {why} (expected NAME=LABEL[,LABEL...])");
            let (name, labels) = spec.split_once('=').ok_or_else(|| bad("no ="))?;
            let name = name.trim();
            if name.is_empty() {
                return Err(bad("empty name"));
            }
            for label in labels.split(',').map(str::trim) {
                if label.is_empty() {
                    return Err(bad("empty label"));
                }
                if let Some(other) = a.by_label.insert(label.into(), name.into()).filter(|o| o != name) {
                    return Err(format!("--arm: label {label:?} is in both {other:?} and {name:?}"));
                }
            }
            if !a.declared.iter().any(|d| d == name) {
                a.declared.push(name.into());
            }
        }
        Ok(a)
    }

    /// Who a side is, when its report says: the checkpoint its record names (evidence before declarations, so
    /// `--arm` never merges two checkpoints), else its label as `--arm` maps it, else its label.
    fn identity(&self, label: Option<&str>, producer: Option<&Producer>) -> Option<String> {
        producer
            .and_then(|p| p.checkpoint.clone())
            .or_else(|| label.and_then(|l| self.by_label.get(l).cloned()))
            .or_else(|| label.map(str::to_string))
    }
}

/// Every comparison report named, or found under a directory named, in path order, each once.
#[derive(Debug, Default)]
pub struct Loaded {
    pub reports: Vec<(String, Comparison)>,
    /// Files whose content (gunzipped) is a report already read: `x.json` beside `x.json.gz`, `d` and `./d`.
    pub duplicates: Vec<Duplicate>,
    /// Files under the directories that are not comparison reports: records, receipts, JSON that is no object.
    pub skipped: usize,
    pub unreadable: Vec<Unreadable>,
    /// The reports' one text tier; absent: public.
    pub text_tier: Option<Tier>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Duplicate {
    pub path: String,
    /// The path read instead (the first in path order).
    pub same_as: String,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Unreadable {
    pub path: String,
    pub error: String,
}

/// A file named must be a comparison report (Err: the caller exits 2). Under a directory, `*.json` and `*.json.gz`
/// of another kind are skipped and files that cannot be read are listed, as `history` does; no report at all is an
/// error. A report is read once however many paths reach its content. Reports of two tiers are an error; on the raw
/// tier each corpus hash is replaced by its HMAC-SHA256 under a salt drawn now and kept nowhere, so the table still
/// groups by corpus and names none.
pub fn load(inputs: &[PathBuf]) -> Result<Loaded, String> {
    let mut l = Loaded::default();
    let mut found = Vec::new();
    for input in inputs {
        if !input.is_dir() {
            let bytes = io::read_bytes(input)?;
            let c = io::comparison_from(&bytes).map_err(|e| format!("{}: {e}", input.display()))?;
            found.push((input.display().to_string(), Sha256::digest(&bytes).to_vec(), c));
            continue;
        }
        let (mut files, mut failed) = (Vec::new(), Vec::new());
        walk(input, &mut files, &mut failed);
        l.unreadable.extend(failed.into_iter().map(|(p, error)| Unreadable { path: p.display().to_string(), error }));
        for f in files {
            let path = f.display().to_string();
            let read = io::read_bytes(&f).and_then(|b| Ok((io::comparison_in(&b)?, Sha256::digest(&b).to_vec())));
            match read {
                Ok((Some(c), digest)) => found.push((path, digest, c)),
                Ok((None, _)) => l.skipped += 1,
                Err(e) => {
                    // read_bytes names the file already.
                    let error = e.strip_prefix(&format!("{path}: ")).unwrap_or(&e).to_string();
                    l.unreadable.push(Unreadable { path, error });
                }
            }
        }
    }
    found.sort_by(|a, b| a.0.cmp(&b.0));
    let mut first: BTreeMap<Vec<u8>, String> = BTreeMap::new();
    for (path, digest, c) in found {
        match first.get(&digest) {
            Some(same_as) if *same_as != path => l.duplicates.push(Duplicate { path, same_as: same_as.clone() }),
            Some(_) => {}
            None => {
                first.insert(digest, path.clone());
                l.reports.push((path, c));
            }
        }
    }
    if l.reports.is_empty() {
        let names: Vec<String> = inputs.iter().map(|p| p.display().to_string()).collect();
        return Err(format!("no kl compare report in {}", names.join(", ")));
    }
    l.text_tier = l.reports[0].1.text_tier;
    for (path, c) in &l.reports {
        super::same_tier(l.text_tier, c.text_tier, path)?;
    }
    if is_raw(l.text_tier) {
        let salt = crate::hygiene::fresh_salt().map_err(|e| e.to_string())?;
        for (_, c) in &mut l.reports {
            c.corpus_sha256 = format!("hmac-sha256:{}", crate::hygiene::keyed(&salt, c.corpus_sha256.as_bytes()));
        }
    }
    l.unreadable.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(l)
}

/// `*.json` and `*.json.gz` under `dir`; a symlinked directory is not entered, so a link cycle cannot loop.
fn walk(dir: &Path, files: &mut Vec<PathBuf>, failed: &mut Vec<(PathBuf, String)>) {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) => return failed.push((dir.to_path_buf(), e.to_string())),
    };
    for entry in entries {
        match entry.and_then(|e| Ok((e.path(), e.file_type()?))) {
            Ok((path, t)) if t.is_dir() => walk(&path, files, failed),
            Ok((path, _)) => {
                let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
                if name.ends_with(".json") || name.ends_with(".json.gz") {
                    files.push(path);
                }
            }
            Err(e) => failed.push((dir.to_path_buf(), e.to_string())),
        }
    }
}

/// One comparison report: one run of a candidate (or of a control) against the reference.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Run {
    pub path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image_digest: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub producer: Option<Producer>,
    pub harness: Harness,
    pub status: Status,
    pub positions: usize,
    pub mean_kl: f64,
    pub p95_kl: f64,
    pub top1_agreement: f64,
    pub categories: Vec<CategoryStats>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Range {
    pub min: f64,
    pub max: f64,
    /// Over the runs; a single run's own value.
    pub mean: f64,
}

impl Range {
    fn of(v: &[f64]) -> Option<Range> {
        let mean = crate::stats::mean(v)?;
        Some(Range {
            min: v.iter().copied().fold(f64::INFINITY, f64::min),
            max: v.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            mean,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CategoryRange {
    pub category: String,
    /// Runs that measured this category.
    pub runs: usize,
    pub min: f64,
    pub max: f64,
}

/// What a group's runs were measured against, beside the corpus: arms of two references, or of one at two k, are
/// never ranked together, and a control only floors its own group.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub struct Reference {
    /// The checkpoint its record names, else its label as `--arm` maps it, else its label, else its model.
    pub identity: String,
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image_digest: Option<String>,
    pub harness: Harness,
    /// The k compared (the smaller of the two records').
    pub top_logprobs: u32,
}

/// One candidate on one image, engine, engine version and execution path, against one reference on one corpus.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Arm {
    /// The row's name: the identity, with what tells it apart when another arm shares the identity.
    pub arm: String,
    pub identity: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image_digest: Option<String>,
    pub harness: Harness,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub engine_version: Option<String>,
    /// Every run, in path order.
    pub runs: Vec<Run>,
    pub count: usize,
    /// One run: no boot spread, and its mean is that run's value, not an average.
    pub single_run: bool,
    pub mean_kl: Range,
    pub categories: Vec<CategoryRange>,
    /// When this arm ran another way than the reference: the highest KL of the reference repeats run this arm's way,
    /// what an engine or execution difference alone gives.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub harness_floor: Option<f64>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
}

/// One arm against the next one up.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Order {
    pub lower: String,
    pub higher: String,
    /// The higher arm's mean KL minus the lower's.
    pub difference: f64,
    pub resolved: bool,
    pub reason: String,
}

/// Every run against one reference on one corpus at one k.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Group {
    pub reference: Reference,
    /// The producer block of the group's first report's reference (in path order), as written: its engine version,
    /// caveats and any other keys.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reference_producer: Option<Producer>,
    pub corpus_sha256: String,
    /// `frozen` for the built-in corpus, else the hash's first digits.
    pub corpus: String,
    /// Reference repeats, in path order.
    pub controls: Vec<Run>,
    /// The highest mean KL among the repeats run the reference's way: what a rerun of the reference alone reads.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub floor_kl: Option<f64>,
    /// Their max − min, with two or more.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub control_spread: Option<f64>,
    /// Lowest mean KL first.
    pub arms: Vec<Arm>,
    /// Each arm against the next.
    pub order: Vec<Order>,
    /// Generalizability Theory (G-theory) reliability across `arms × shared categories` when >=2 arms and >=2 shared
    /// categories exist.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reliability: Option<crate::stats::gtheory::GStudy>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Missing {
    /// None for an `--arm` name none of whose labels occurs.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reference: Option<Reference>,
    pub arm: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub corpus: Option<String>,
}

/// `kl table --json-out`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Table {
    pub schema: String,
    pub tool: ToolInfo,
    /// The reports' text tier; absent: public. A raw-tier table is lab-only and its corpus hashes are keyed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_tier: Option<Tier>,
    /// Comparison reports read, each once.
    pub reports: usize,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub duplicates: Vec<Duplicate>,
    /// JSON files under the directories given that are not comparison reports (records, receipts, ...).
    pub skipped: usize,
    pub unreadable: Vec<Unreadable>,
    /// By reference, then corpus.
    pub groups: Vec<Group>,
    /// An arm without a run on a corpus its reference was measured on, and `--arm` names never seen.
    pub missing: Vec<Missing>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct ArmKey {
    identity: String,
    image_digest: Option<String>,
    harness: Harness,
    engine_version: Option<String>,
}

/// One group's runs while the reports are read.
#[derive(Default)]
struct Acc {
    reference_producer: Option<Producer>,
    controls: Vec<Run>,
    arms: BTreeMap<ArmKey, Vec<Run>>,
}

/// The highest mean KL of the reference repeats whose harness `keep` accepts and, with two or more, their spread.
fn control_stats(controls: &[Run], keep: impl Fn(&Harness) -> bool) -> Option<(f64, Option<f64>)> {
    let v: Vec<f64> = controls.iter().filter(|r| keep(&r.harness)).map(|r| r.mean_kl).collect();
    let r = Range::of(&v)?;
    Some((r.max, (v.len() >= 2).then_some(r.max - r.min)))
}

/// The highest mean KL of the reference repeats run `way`: on its execution path and, when it names its engine, on
/// that engine (a repeat by an unnamed engine does not show what a named one alone gives).
fn same_harness_floor(controls: &[Run], way: &Harness) -> Option<f64> {
    let runs_so = |h: &Harness| h.execution == way.execution && (way.engine.is_none() || h.engine == way.engine);
    control_stats(controls, runs_so).map(|(f, _)| f)
}

fn short(digest: &str) -> &str {
    &digest[..digest.char_indices().nth(15).map_or(digest.len(), |(i, _)| i)]
}

/// Groups the reports by reference, corpus and k, splits reference repeats from arms, and reads each arm's runs
/// against the controls and the next arm.
pub fn build(l: Loaded, arms: &Arms) -> Table {
    let frozen_std = preset_sha256(CorpusPreset::Standard);
    let frozen_ext = preset_sha256(CorpusPreset::Extended);
    let text_tier = l.text_tier;
    let reports = l.reports.len();
    let mut labels = BTreeSet::new();
    let mut groups: BTreeMap<(Reference, String), Acc> = BTreeMap::new();
    for (path, c) in l.reports {
        labels.extend(c.reference_label.clone().into_iter().chain(c.candidate_label.clone()));
        let rp = c.reference_producer.as_ref();
        let reference = Reference {
            identity: arms.identity(c.reference_label.as_deref(), rp).unwrap_or_else(|| c.reference_model.clone()),
            model: c.reference_model.clone(),
            image_digest: c.reference_image_digest.clone(),
            harness: Harness::of(rp, &c.methods[0]),
            top_logprobs: c.top_logprobs,
        };
        // A candidate its report does not identify is its own arm, never a control and never merged.
        let candidate = arms.identity(c.candidate_label.as_deref(), c.candidate_producer.as_ref());
        let control = candidate.as_deref() == Some(reference.identity.as_str());
        let g = groups.entry((reference, c.corpus_sha256.clone())).or_default();
        if g.controls.is_empty() && g.arms.is_empty() {
            g.reference_producer = c.reference_producer;
        }
        let run = Run {
            label: c.candidate_label,
            model: c.candidate_model,
            image_digest: c.candidate_image_digest,
            harness: Harness::of(c.candidate_producer.as_ref(), &c.methods[1]),
            producer: c.candidate_producer,
            status: c.status,
            positions: c.positions,
            mean_kl: c.mean_kl,
            p95_kl: c.p95_kl,
            top1_agreement: c.top1_agreement,
            categories: c.categories,
            path,
        };
        if control {
            g.controls.push(run);
        } else {
            let key = ArmKey {
                identity: candidate.unwrap_or_else(|| run.path.clone()),
                image_digest: run.image_digest.clone(),
                harness: run.harness.clone(),
                engine_version: run.producer.as_ref().and_then(|p| p.engine_version.clone()),
            };
            g.arms.entry(key).or_default().push(run);
        }
    }
    let names = arm_names(groups.values().flat_map(|g| g.arms.keys()));
    let corpus_name = |sha: &str| {
        if sha == frozen_std {
            "frozen".to_string()
        } else if sha == frozen_ext {
            "frozen-extended".to_string()
        } else {
            short(sha).to_string()
        }
    };

    // Missing: per reference, every corpus it was measured on (controls included), for each arm without a run there.
    let mut missing = Vec::new();
    let mut corpora: BTreeMap<&Reference, BTreeSet<&str>> = BTreeMap::new();
    let mut seen: BTreeMap<(&Reference, &ArmKey), BTreeSet<&str>> = BTreeMap::new();
    for ((reference, corpus), g) in &groups {
        corpora.entry(reference).or_default().insert(corpus);
        for key in g.arms.keys() {
            seen.entry((reference, key)).or_default().insert(corpus);
        }
    }
    for ((reference, key), have) in &seen {
        for corpus in corpora[reference].difference(have) {
            missing.push(Missing {
                reference: Some((*reference).clone()),
                arm: names[*key].clone(),
                corpus: Some(corpus_name(corpus)),
            });
        }
    }
    for name in &arms.declared {
        if !arms.by_label.iter().any(|(label, n)| n == name && labels.contains(label)) {
            missing.push(Missing { reference: None, arm: name.clone(), corpus: None });
        }
    }

    let mut groups = groups
        .into_iter()
        .map(|((reference, corpus_sha256), g)| {
            let rh = &reference.harness;
            let (floor_kl, control_spread) =
                control_stats(&g.controls, |h| h.matches(rh)).map_or((None, None), |(f, s)| (Some(f), s));
            let mut arms: Vec<Arm> =
                g.arms.into_iter().map(|(key, runs)| arm(&names[&key], key, runs, &g.controls, rh, floor_kl)).collect();
            arms.sort_by(|a, b| a.mean_kl.mean.total_cmp(&b.mean_kl.mean).then_with(|| a.arm.cmp(&b.arm)));
            let widest = arms
                .iter()
                .filter(|a| !a.single_run)
                .map(|a| (a.mean_kl.max - a.mean_kl.min, a.arm.as_str()))
                .max_by(|x, y| x.0.total_cmp(&y.0));
            let order = arms.windows(2).map(|w| order(&w[0], &w[1], &g.controls, rh, widest)).collect();
            let reliability = group_reliability(&arms);
            Group {
                corpus: corpus_name(&corpus_sha256),
                reference,
                reference_producer: g.reference_producer,
                corpus_sha256,
                controls: g.controls,
                floor_kl,
                control_spread,
                arms,
                order,
                reliability,
            }
        })
        .collect::<Vec<Group>>();
    // The built-in corpus first, by name rather than by hash.
    groups.sort_by(|a, b| {
        (&a.reference.identity, &a.corpus, &a.reference, &a.corpus_sha256).cmp(&(
            &b.reference.identity,
            &b.corpus,
            &b.reference,
            &b.corpus_sha256,
        ))
    });
    Table {
        schema: TABLE_SCHEMA.into(),
        tool: ToolInfo::default(),
        text_tier,
        reports,
        duplicates: l.duplicates,
        skipped: l.skipped,
        unreadable: l.unreadable,
        groups,
        missing,
    }
}

/// Two-way G-study across `arms × shared categories` (using each arm's mean KL per category across its runs).
fn group_reliability(arms: &[Arm]) -> Option<crate::stats::gtheory::GStudy> {
    if arms.len() < 2 {
        return None;
    }
    let arm_cat_means: Vec<BTreeMap<&str, f64>> = arms
        .iter()
        .map(|a| {
            let mut sums: BTreeMap<&str, (f64, usize)> = BTreeMap::new();
            for c in a.runs.iter().flat_map(|r| &r.categories) {
                let e = sums.entry(c.category.as_str()).or_insert((0.0, 0));
                e.0 += c.mean_kl;
                e.1 += 1;
            }
            sums.into_iter().map(|(k, (s, n))| (k, s / n as f64)).collect()
        })
        .collect();
    let shared: Vec<&str> =
        arm_cat_means[0].keys().copied().filter(|cat| arm_cat_means[1..].iter().all(|m| m.contains_key(cat))).collect();
    if shared.len() < 2 {
        return None;
    }
    let matrix: Vec<Vec<f64>> = arm_cat_means.iter().map(|m| shared.iter().map(|cat| m[cat]).collect()).collect();
    crate::stats::gtheory::g_study(&matrix)
}

/// The identity alone, or with what tells it apart from another arm of the same identity.
fn arm_names<'a>(keys: impl Iterator<Item = &'a ArmKey>) -> BTreeMap<ArmKey, String> {
    let mut by_id: BTreeMap<&str, BTreeSet<&ArmKey>> = BTreeMap::new();
    for k in keys {
        by_id.entry(&k.identity).or_default().insert(k);
    }
    let mut out = BTreeMap::new();
    for (id, ks) in by_id {
        let images = ks.iter().map(|k| &k.image_digest).collect::<BTreeSet<_>>().len() > 1;
        let engines = ks.iter().map(|k| &k.harness.engine).collect::<BTreeSet<_>>().len() > 1;
        let versions = ks.iter().map(|k| &k.engine_version).collect::<BTreeSet<_>>().len() > 1;
        let paths = ks.iter().map(|k| &k.harness.execution).collect::<BTreeSet<_>>().len() > 1;
        for k in ks {
            let mut parts = Vec::new();
            if images {
                parts.push(format!("image {}", k.image_digest.as_deref().map_or("unnamed", short)));
            }
            if engines {
                parts.push(k.harness.engine.clone().unwrap_or_else(|| "unnamed engine".into()));
            }
            if versions {
                parts.push(format!("version {}", k.engine_version.as_deref().unwrap_or("unnamed")));
            }
            if paths {
                parts.push(k.harness.execution.clone());
            }
            let name = if parts.is_empty() { id.to_string() } else { format!("{id} [{}]", parts.join(", ")) };
            out.insert(k.clone(), name);
        }
    }
    out
}

fn arm(name: &str, key: ArmKey, runs: Vec<Run>, controls: &[Run], rh: &Harness, floor: Option<f64>) -> Arm {
    let ArmKey { identity, image_digest, harness, engine_version } = key;
    let means: Vec<f64> = runs.iter().map(|r| r.mean_kl).collect();
    let mean_kl = Range::of(&means).expect("an arm holds a run");
    let mut cats: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    for c in runs.iter().flat_map(|r| &r.categories) {
        cats.entry(&c.category).or_default().push(c.mean_kl);
    }
    let categories = cats
        .into_iter()
        .map(|(category, v)| {
            let r = Range::of(&v).expect("a category holds a value");
            CategoryRange { category: category.into(), runs: v.len(), min: r.min, max: r.max }
        })
        .collect();
    let mut notes = Vec::new();
    if runs.len() == 1 {
        notes.push("single run: no boot spread".into());
    }
    let cross = !harness.matches(rh);
    let harness_floor = if cross { same_harness_floor(controls, &harness) } else { None };
    if cross {
        notes.push(match harness_floor {
            Some(f) => format!(
                "ran {} against a reference run {}: the same-harness control reads {f:.4}, what that difference alone gives",
                harness.show(),
                rh.show()
            ),
            None => format!(
                "ran {} against a reference run {}, with no same-harness control: the KL mixes engine and quantization \
                 differences",
                harness.show(),
                rh.show()
            ),
        });
    }
    if let Some(f) = if cross { harness_floor } else { floor }.filter(|f| mean_kl.max <= *f) {
        notes.push(format!("within the control floor {f:.4}: not told apart from the reference"));
    }
    let caveats: BTreeSet<&str> =
        runs.iter().filter_map(|r| r.producer.as_ref()).flat_map(|p| p.caveats.iter().map(String::as_str)).collect();
    if !caveats.is_empty() {
        notes.push(format!("caveats: {}", caveats.into_iter().collect::<Vec<_>>().join("; ")));
    }
    Arm {
        arm: name.into(),
        identity,
        image_digest,
        harness,
        engine_version,
        count: runs.len(),
        single_run: runs.len() == 1,
        runs,
        mean_kl,
        categories,
        harness_floor,
        notes,
    }
}

/// Whether the runs order `a` below `b` (a's mean is not above b's). `widest` is the group's widest boot spread and
/// its arm: what a single run, which has none of its own, is judged against.
fn order(a: &Arm, b: &Arm, controls: &[Run], rh: &Harness, widest: Option<(f64, &str)>) -> Order {
    let difference = b.mean_kl.mean - a.mean_kl.mean;
    let verdict = |resolved: bool, reason: String| Order {
        lower: a.arm.clone(),
        higher: b.arm.clone(),
        difference,
        resolved,
        reason,
    };
    let mut noise: Vec<(f64, String)> = Vec::new();
    if let Some((spread, arm)) = widest.filter(|_| a.single_run || b.single_run) {
        noise.push((spread, format!("the boot spread of {arm} (the group's widest)")));
    }
    for x in [a, b] {
        if x.count >= 2 {
            noise.push((x.mean_kl.max - x.mean_kl.min, format!("the boot spread of {}", x.arm)));
        }
        if let Some((_, Some(s))) = control_stats(controls, |h| h.matches(&x.harness)) {
            noise.push((s, "the control spread".into()));
        }
    }
    if a.harness != b.harness {
        // Two named engines that differ: at least one is not the reference's, even when the reference names none.
        let engines_differ = matches!((&a.harness.engine, &b.harness.engine), (Some(x), Some(y)) if x != y);
        for x in [a, b].into_iter().filter(|x| engines_differ || !x.harness.matches(rh)) {
            match same_harness_floor(controls, &x.harness) {
                Some(f) => noise.push((f, format!("the same-harness floor of {}", x.arm))),
                None => {
                    let why =
                        format!("different harnesses, no same-harness control for {} ({})", x.arm, x.harness.show());
                    return verdict(false, why);
                }
            }
        }
    }
    if a.single_run && b.single_run {
        return verdict(false, format!("single runs on both sides: no boot spread to judge {difference:.4} against"));
    }
    if a.mean_kl.max >= b.mean_kl.min {
        let r = |x: &Arm| format!("{:.4}–{:.4}", x.mean_kl.min, x.mean_kl.max);
        return verdict(false, format!("runs overlap ({} against {}): the order reverses between runs", r(a), r(b)));
    }
    // Not both single, so a multi-run arm has put its boot spread in.
    let Some((n, which)) = noise.iter().max_by(|x, y| x.0.total_cmp(&y.0)) else {
        return verdict(false, "no spread to judge the difference against".into());
    };
    if difference <= *n {
        verdict(false, format!("difference of means {difference:.4} within {which} {n:.4}"))
    } else {
        verdict(true, format!("difference of means {difference:.4} exceeds {which} {n:.4}"))
    }
}

/// A Markdown table cell: pipes escaped, one line.
fn cell(s: &str) -> String {
    s.replace('|', "\\|").replace(['\n', '\r'], " ")
}

fn run_name(r: &Run) -> String {
    cell(r.label.as_deref().unwrap_or(&r.path))
}

fn reference_line(r: &Reference) -> String {
    format!(
        "{} (model {}, image {}, run {}, top-{})",
        cell(&r.identity),
        cell(&r.model),
        r.image_digest.as_deref().map_or("unnamed", short),
        r.harness.show(),
        r.top_logprobs
    )
}

/// The table as Markdown: per reference and corpus, the controls, one row per arm with every run, the per-category
/// ranges, the order and the notes; then what is missing, read twice or could not be read.
pub fn to_markdown(t: &Table) -> String {
    let mut s = String::from("# KL table\n\n");
    if is_raw(t.text_tier) {
        // The tier as a JSON label, so hygiene flags a copy of this page as it flags the reports.
        s += &format!("Lab-only: raw tier {}.\n\n", serde_json::json!({"text_tier": t.text_tier}));
    }
    s += &format!("{} comparison report{}", t.reports, if t.reports == 1 { "" } else { "s" });
    if !t.duplicates.is_empty() {
        s += &format!(", {} duplicate{} read once", t.duplicates.len(), if t.duplicates.len() == 1 { "" } else { "s" });
    }
    if t.skipped > 0 {
        s += &format!(", {} other JSON file{} skipped", t.skipped, if t.skipped == 1 { "" } else { "s" });
    }
    s += &format!(". {LEGEND}\n");
    for g in &t.groups {
        s += &format!("\n## Reference {}, corpus {}\n\n", cell(&g.reference.identity), g.corpus);
        s += &format!("Reference {}.", reference_line(&g.reference));
        if let Some(caveats) = g.reference_producer.as_ref().map(|p| &p.caveats).filter(|c| !c.is_empty()) {
            s += &format!(" Reference caveats: {}.", cell(&caveats.join("; ")));
        }
        if g.controls.is_empty() {
            s += " No control (reference repeat): no floor.\n";
        } else {
            let each: Vec<String> = g
                .controls
                .iter()
                .map(|r| {
                    format!(
                        "{} {:.4} (top-1 {:.2} %, {})",
                        run_name(r),
                        r.mean_kl,
                        r.top1_agreement * 100.0,
                        r.harness.show()
                    )
                })
                .collect();
            s += &format!(" Controls: {}", each.join("; "));
            if let Some(f) = g.floor_kl {
                s += &format!("; floor {f:.4}");
            }
            if let Some(sp) = g.control_spread {
                s += &format!(", spread {sp:.4}");
            }
            s += ".\n";
        }
        if g.arms.is_empty() {
            continue;
        }
        s += "\n| arm | runs | mean KL | boot spread | each run: mean KL / p95 / top-1 | harness |\n|---|--:|--:|--:|---|---|\n";
        for a in &g.arms {
            let runs: Vec<String> = a
                .runs
                .iter()
                .map(|r| {
                    format!("{} {:.4} / {:.4} / {:.2} %", run_name(r), r.mean_kl, r.p95_kl, r.top1_agreement * 100.0)
                })
                .collect();
            let spread =
                if a.single_run { "—".to_string() } else { format!("{:.4}–{:.4}", a.mean_kl.min, a.mean_kl.max) };
            let mut how = a.harness.show();
            if let Some(v) = &a.engine_version {
                how += &format!(" (version {v})");
            }
            if let Some(f) = a.harness_floor {
                how += &format!(" (same-harness floor {f:.4})");
            }
            s += &format!(
                "| {} | {}{} | {:.4} | {spread} | {} | {} |\n",
                cell(&a.arm),
                a.count,
                if a.single_run { " (single run)" } else { "" },
                a.mean_kl.mean,
                runs.join("; "),
                cell(&how)
            );
        }
        let cats: BTreeSet<&str> =
            g.arms.iter().flat_map(|a| a.categories.iter().map(|c| c.category.as_str())).collect();
        if !cats.is_empty() {
            s += "\nMean KL by category, min–max over the runs:\n\n| arm |";
            for c in &cats {
                s += &format!(" {} |", cell(c));
            }
            s += "\n|---|";
            s += &"--:|".repeat(cats.len());
            s += "\n";
            for a in &g.arms {
                s += &format!("| {} |", cell(&a.arm));
                for c in &cats {
                    s += &match a.categories.iter().find(|x| x.category == *c) {
                        Some(x) if x.min == x.max => format!(" {:.4} |", x.min),
                        Some(x) => format!(" {:.4}–{:.4} |", x.min, x.max),
                        None => " — |".into(),
                    };
                }
                s += "\n";
            }
        }
        if !g.order.is_empty() {
            s += "\nOrder, lowest mean KL first:\n\n";
            for o in &g.order {
                let verdict = if o.resolved { "resolved" } else { "not resolved" };
                s += &format!("- {} below {}: {verdict}, {}\n", cell(&o.lower), cell(&o.higher), o.reason);
            }
        }
        if let Some(ref rel) = g.reliability {
            s += &format!(
                "\nReliability (G-theory, {} arms × {} categories): {}.\n",
                rel.arms,
                rel.items,
                rel.summary()
            );
        }
        let notes: Vec<String> =
            g.arms.iter().flat_map(|a| a.notes.iter().map(move |n| format!("{}: {n}", cell(&a.arm)))).collect();
        if !notes.is_empty() {
            s += "\nNotes:\n\n";
            for n in notes {
                s += &format!("- {n}\n");
            }
        }
    }
    if !t.missing.is_empty() {
        s += "\n## Missing\n\n";
        for m in &t.missing {
            s += &match (&m.reference, &m.corpus) {
                (Some(r), Some(c)) => {
                    format!("- {} has no run against {} on corpus {c}\n", cell(&m.arm), reference_line(r))
                }
                _ => format!("- {} (declared with --arm): none of its labels occurs\n", cell(&m.arm)),
            };
        }
    }
    if !t.duplicates.is_empty() {
        s += "\n## Duplicates\n\n";
        for d in &t.duplicates {
            s += &format!("- {}: the same content as {}, read once\n", cell(&d.path), cell(&d.same_as));
        }
    }
    if !t.unreadable.is_empty() {
        s += "\n## Unreadable\n\n";
        for u in &t.unreadable {
            s += &format!("- {}: {}\n", cell(&u.path), cell(&u.error));
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::super::corpus_sha256;
    use super::*;

    const SAMPLED: &str = "sha256:5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a";

    fn report(reference: &str, candidate: &str, corpus: &str, mean: f64) -> Comparison {
        serde_json::from_value(json!({
            "schema": "sonde-llm/kl-compare/v1", "need": "N12", "status": "PASS",
            "reference_model": "m", "reference_label": reference, "candidate_model": "m", "candidate_label": candidate,
            "corpus_sha256": corpus, "methods": ["prompt_logprobs", "prompt_logprobs"], "top_logprobs": 20,
            "matched_by": "token_id", "positions": 100, "uncovered": 0, "mean_kl": mean, "p95_kl": mean * 4.0,
            "max_kl": mean * 10.0, "top1_agreement": 1.0 - mean, "top5_agreement": 0.9, "delta_positions": 100,
            "categories": [{"category": "code", "positions": 50, "mean_kl": mean * 0.5, "top1_agreement": 0.99},
                           {"category": "prose", "positions": 50, "mean_kl": mean * 1.5, "top1_agreement": 0.97}],
            "worst": [], "thresholds": {}
        }))
        .unwrap()
    }

    fn with(mut c: Comparison, f: impl FnOnce(&mut Comparison)) -> Comparison {
        f(&mut c);
        c
    }

    fn engine(name: &str) -> Producer {
        Producer { engine: Some(name.into()), ..Default::default() }
    }

    fn loaded(reports: Vec<Comparison>) -> Loaded {
        let reports = reports.into_iter().enumerate().map(|(i, c)| (format!("r{i:02}.json"), c)).collect();
        Loaded { reports, ..Default::default() }
    }

    fn table(reports: Vec<Comparison>, specs: &[&str]) -> Table {
        build(loaded(reports), &Arms::parse(&specs.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap())
    }

    fn names(g: &Group) -> Vec<&str> {
        g.arms.iter().map(|a| a.arm.as_str()).collect()
    }

    #[test]
    fn every_run_stays_visible_and_overlapping_runs_are_not_ranked() {
        let frozen = corpus_sha256();
        let mut rs = Vec::new();
        let runs = [
            ("a1", 0.010, Some(0.030)),
            ("a2", 0.011, Some(0.031)),
            ("b1", 0.020, Some(0.040)),
            ("b2", 0.021, Some(0.041)),
            ("c1", 0.023, Some(0.045)),
            ("c2", 0.019, Some(0.046)),
            ("d1", 0.050, None),
            ("ref-r", 0.004, None),
        ];
        for (label, f, s) in runs {
            rs.push(report("ref", label, &frozen, f));
            if let Some(s) = s {
                rs.push(report("ref", label, SAMPLED, s));
            }
        }
        // c's boots group by the checkpoint their records name; a and b by --arm; ref-r is a rerun of the reference.
        for r in rs.iter_mut().filter(|r| r.candidate_label.as_deref().is_some_and(|l| l.starts_with('c'))) {
            r.candidate_producer = Some(Producer { checkpoint: Some("org/c@1".into()), ..Default::default() });
        }
        let t = table(rs, &["a=a1,a2", "b=b1, b2", "ref=ref-r", "e=e1"]);
        assert_eq!((t.schema.as_str(), t.reports, t.groups.len()), (TABLE_SCHEMA, 14, 2));
        let g = &t.groups[0];
        assert_eq!((g.reference.identity.as_str(), g.corpus.as_str()), ("ref", "frozen"));
        assert_eq!((g.controls.len(), g.floor_kl, g.control_spread), (1, Some(0.004), None));
        assert_eq!(names(g), ["a", "b", "org/c@1", "d1"]);
        let b = &g.arms[1];
        assert_eq!((b.count, b.single_run, b.mean_kl.min, b.mean_kl.max), (2, false, 0.020, 0.021));
        assert_eq!(b.runs.iter().map(|r| r.label.as_deref().unwrap()).collect::<Vec<_>>(), ["b1", "b2"]);
        assert_eq!((b.categories[0].category.as_str(), b.categories[0].runs), ("code", 2));
        assert_eq!((b.categories[0].min, b.categories[0].max), (0.010, 0.0105));
        let d = &g.arms[3];
        assert!(d.single_run && d.notes[0].starts_with("single run"), "{d:?}");
        // a below b by more than either boot spread; b and c interleave; c below d by more than c's spread.
        let verdicts: Vec<bool> = g.order.iter().map(|o| o.resolved).collect();
        assert_eq!(verdicts, [true, false, true], "{:?}", g.order);
        assert!(g.order[0].reason.contains("exceeds the boot spread"), "{:?}", g.order[0]);
        assert!(g.order[1].reason.contains("order reverses between runs"), "{:?}", g.order[1]);
        // d was never run on the sampled corpus; e was declared and none of its labels occurs.
        let missing: Vec<(Option<&str>, &str, Option<&str>)> = t
            .missing
            .iter()
            .map(|m| (m.reference.as_ref().map(|r| r.identity.as_str()), m.arm.as_str(), m.corpus.as_deref()))
            .collect();
        assert_eq!(missing, [(Some("ref"), "d1", Some("sha256:5a5a5a5a")), (None, "e", None)]);
        assert!(t.groups[1].floor_kl.is_none() && t.groups[1].arms.len() == 3);
        let md = to_markdown(&t);
        if std::env::var_os("SONDE_LLM_TEST_VERBOSE").is_some() {
            eprintln!("{md}");
        }
        assert!(md.contains("| d1 | 1 (single run) | 0.0500 | — |"), "{md}");
        assert!(md.contains("- b below org/c@1: not resolved, runs overlap (0.0200–0.0210 against 0.0190–0.0230)"));
        assert!(md.contains("- d1 has no run against ref (model m, image unnamed,"), "{md}");
        assert!(md.contains("floor 0.0040"), "{md}");
    }

    #[test]
    fn a_report_read_twice_is_one_run() {
        let dir = tempfile::tempdir().unwrap();
        let d = dir.path().join("d");
        std::fs::create_dir_all(&d).unwrap();
        // One boot kept plain and gzipped (gzip -k), and one other boot.
        let a1 = report("ref", "a1", "sha256:00", 0.0265);
        io::write(&d.join("kl-a1.json"), &a1).unwrap();
        io::write(&d.join("kl-a1.json.gz"), &a1).unwrap();
        io::write(&d.join("kl-b1.json"), &report("ref", "b1", "sha256:00", 0.0272)).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(d.join("kl-b1.json"), d.join("link.json")).unwrap();
        // The same directory under two spellings, and a file named on its own.
        let l = load(&[d.clone(), d.join("."), d.join("kl-a1.json")]).unwrap();
        assert_eq!(l.reports.len(), 2, "{:?}", l.duplicates);
        assert!(l.duplicates.iter().any(|x| x.path.ends_with("kl-a1.json.gz")), "{:?}", l.duplicates);
        let t = build(l, &Arms::default());
        let g = &t.groups[0];
        assert!(g.arms.iter().all(|a| a.single_run), "{:?}", g.arms);
        assert!(!g.order[0].resolved, "{:?}", g.order);
        assert!(to_markdown(&t).contains("## Duplicates"));
    }

    #[test]
    fn a_candidate_its_report_does_not_identify_is_its_own_arm() {
        // kl record then kl score without --label: one served name on every side.
        let bare =
            |mean| with(report("x", "x", "sha256:00", mean), |c| (c.reference_label, c.candidate_label) = (None, None));
        let t = table(vec![bare(0.040), bare(0.010), bare(0.001)], &[]);
        let g = &t.groups[0];
        assert_eq!((g.reference.identity.as_str(), g.controls.len()), ("m", 0));
        assert_eq!(names(g), ["r02.json", "r01.json", "r00.json"]);
        assert!(g.arms.iter().all(|a| a.single_run));
        // A labelled reference with unlabelled candidates: never merged into one arm.
        let cand = |mean| with(report("bf16", "x", "sha256:00", mean), |c| c.candidate_label = None);
        assert_eq!(table(vec![cand(0.040), cand(0.010)], &[]).groups[0].arms.len(), 2);
    }

    #[test]
    fn a_recorded_checkpoint_wins_over_arm() {
        let ckpt = |name: &str| Some(Producer { checkpoint: Some(name.into()), ..Default::default() });
        let rs = vec![
            with(report("ref", "x", "sha256:00", 0.010), |c| c.candidate_producer = ckpt("org/a@1")),
            with(report("ref", "x", "sha256:00", 0.030), |c| c.candidate_producer = ckpt("org/b@1")),
            // --arm ref=...,z cannot make a recorded checkpoint a rerun of the reference.
            with(report("ref", "z", "sha256:00", 0.020), |c| {
                (c.reference_producer, c.candidate_producer) = (ckpt("org/base@1"), ckpt("org/q@1"))
            }),
        ];
        let t = table(rs, &["A=x", "org/base@1=z"]);
        let g = t.groups.iter().find(|g| g.reference.identity == "ref").unwrap();
        assert_eq!(names(g), ["org/a@1", "org/b@1"]);
        let base = t.groups.iter().find(|g| g.reference.identity == "org/base@1").unwrap();
        assert_eq!((base.controls.len(), names(base)), (0, vec!["org/q@1"]));
        // Their labels occur, so neither declared name is missing.
        assert!(t.missing.is_empty(), "{:?}", t.missing);
    }

    #[test]
    fn arms_against_different_references_or_k_are_never_ranked_together() {
        let on = |model: &str, digest: Option<&str>, label: &str, mean| {
            with(report("bf16", label, "sha256:00", mean), |c| {
                (c.reference_model, c.reference_image_digest) = (model.into(), digest.map(str::to_string))
            })
        };
        let rs = vec![
            on("model-a", Some("sha256:aa"), "bf16", 0.0),
            on("model-a", Some("sha256:aa"), "qa", 0.010),
            on("model-b", Some("sha256:bb"), "qb", 0.030),
            on("model-b", None, "qc", 0.020),
            with(on("model-a", Some("sha256:aa"), "qd", 0.040), |c| c.top_logprobs = 5),
            with(on("model-a", Some("sha256:aa"), "qe", 0.050), |c| {
                c.reference_producer = Some(Producer { execution: Some("reference-forward".into()), ..engine("torch") })
            }),
        ];
        let t = table(rs, &[]);
        assert_eq!(t.groups.len(), 5);
        assert!(t.groups.iter().all(|g| g.arms.len() == 1 && g.order.is_empty()), "{:?}", t.groups);
        // model-a's control floors model-a's arm only.
        let floored: Vec<&str> = t.groups.iter().filter(|g| g.floor_kl.is_some()).flat_map(names).collect();
        assert_eq!(floored, ["qa"]);
    }

    #[test]
    fn two_single_runs_are_never_ranked() {
        let rs = vec![
            report("ref", "a", "sha256:00", 0.0265),
            report("ref", "b", "sha256:00", 0.0272),
            report("ref", "ref", "sha256:00", 0.0),
            report("ref", "ref", "sha256:00", 0.0),
        ];
        let g = &table(rs, &[]).groups[0];
        assert_eq!((g.control_spread, g.order.len()), (Some(0.0), 1));
        assert!(!g.order[0].resolved && g.order[0].reason.starts_with("single runs on both sides"), "{:?}", g.order);
    }

    #[test]
    fn a_corpus_with_controls_only_still_lists_the_missing_arms() {
        let rs = vec![
            report("ref", "a", "sha256:11", 0.01),
            report("ref", "b", "sha256:11", 0.02),
            report("ref", "ref", "sha256:22", 0.001),
        ];
        let t = table(rs, &[]);
        let missing: Vec<(&str, Option<&str>)> =
            t.missing.iter().map(|m| (m.arm.as_str(), m.corpus.as_deref())).collect();
        assert_eq!(missing, [("a", Some("sha256:22")), ("b", Some("sha256:22"))]);
    }

    #[test]
    fn engine_versions_are_separate_arms() {
        let v = |version: &str, mean| {
            with(report("ref", "q", "sha256:00", mean), |c| {
                c.candidate_producer = Some(Producer { engine_version: Some(version.into()), ..engine("vllm") })
            })
        };
        let g = &table(vec![v("0.11", 0.010), v("0.12", 0.020)], &[]).groups[0];
        assert_eq!(names(g), ["q [version 0.11]", "q [version 0.12]"]);
        assert!(g.arms.iter().all(|a| a.single_run));
    }

    #[test]
    fn two_named_engines_need_same_harness_controls_against_an_unnamed_reference() {
        let on = |name: &str, label: &str, mean| {
            with(report("ref", label, "sha256:00", mean), |c| c.candidate_producer = Some(engine(name)))
        };
        let mut rs =
            vec![on("vllm", "v", 0.010), on("vllm", "v", 0.011), on("sglang", "s", 0.040), on("sglang", "s", 0.041)];
        let g = &table(rs.clone(), &[]).groups[0];
        assert!(!g.order[0].resolved && g.order[0].reason.starts_with("different harnesses, no same-harness control"));
        // A repeat by an unnamed engine does not show what either named engine alone gives.
        let unnamed = report("ref", "ref", "sha256:00", 0.001);
        let g = &table([rs.clone(), vec![unnamed]].concat(), &[]).groups[0];
        assert_eq!((g.controls.len(), g.floor_kl), (1, Some(0.001)));
        assert!(!g.order[0].resolved && g.order[0].reason.starts_with("different harnesses, no same-harness control"));
        // With a reference repeat run each way, the gap is read against those floors.
        rs.extend([on("vllm", "ref", 0.002), on("sglang", "ref", 0.003)]);
        let g = &table(rs, &[]).groups[0];
        assert!(g.order[0].resolved && g.order[0].reason.contains("same-harness floor"), "{:?}", g.order);
    }

    #[test]
    fn an_arm_with_no_engine_named_does_not_bridge_to_a_named_one() {
        let run = |label: &str, by: Option<&str>, mean| {
            with(report("ref", label, "sha256:00", mean), |c| c.candidate_producer = by.map(engine))
        };
        let rs = vec![
            run("u", None, 0.010),
            run("u", None, 0.0105),
            run("v", Some("vllm"), 0.020),
            run("v", Some("vllm"), 0.021),
        ];
        // Against a reference run by a third engine, v needs a same-harness control even beside an unnamed arm.
        let named = rs.iter().cloned().map(|r| with(r, |c| c.reference_producer = Some(engine("sglang")))).collect();
        let g = &table(named, &[]).groups[0];
        assert!(
            !g.order[0].resolved && g.order[0].reason.starts_with("different harnesses, no same-harness control for v")
        );
        // Against an unnamed reference, both arms match it: ranked on their spreads.
        let g = &table(rs, &[]).groups[0];
        assert!(g.order[0].resolved, "{:?}", g.order);
    }

    #[test]
    fn a_single_run_is_judged_against_the_widest_boot_spread() {
        let rs = vec![
            report("ref", "m", "sha256:00", 0.020),
            report("ref", "m", "sha256:00", 0.0205),
            report("ref", "s", "sha256:00", 0.030),
            report("ref", "w", "sha256:00", 0.050),
            report("ref", "w", "sha256:00", 0.060),
        ];
        let g = &table(rs, &[]).groups[0];
        assert_eq!(names(g), ["m", "s", "w"]);
        // m's own spread (0.0005) would separate it from s; w's (0.0100) does not.
        assert!(!g.order[0].resolved, "{:?}", g.order);
        assert!(
            g.order[0].reason.ends_with("within the boot spread of w (the group's widest) 0.0100"),
            "{:?}",
            g.order
        );
        assert!(g.order[1].resolved, "{:?}", g.order);
    }

    #[test]
    fn the_reference_producer_stays_in_the_table() {
        let producer = Producer {
            engine_version: Some("1.0".into()),
            caveats: vec!["one device".into()],
            extra: [("device".to_string(), json!("cpu"))].into(),
            ..engine("torch")
        };
        let rs = vec![
            with(report("ref", "a", "sha256:00", 0.01), |c| c.reference_producer = Some(producer.clone())),
            with(report("ref", "b", "sha256:00", 0.02), |c| c.reference_producer = Some(producer.clone())),
        ];
        let t = table(rs, &[]);
        assert_eq!(t.groups[0].reference_producer.as_ref(), Some(&producer));
        let v = serde_json::to_value(&t).unwrap();
        let p = &v["groups"][0]["reference_producer"];
        assert_eq!(
            (&p["engine_version"], &p["caveats"][0], &p["device"]),
            (&json!("1.0"), &json!("one device"), &json!("cpu"))
        );
        assert!(to_markdown(&t).contains("Reference caveats: one device."));
    }

    #[test]
    fn a_cross_harness_arm_is_read_against_its_same_harness_control() {
        let frozen = corpus_sha256();
        let reference = Producer { checkpoint: Some("org/base@1".into()), ..Default::default() };
        let forward = |checkpoint: &str| Producer {
            execution: Some("reference-forward".into()),
            checkpoint: Some(checkpoint.into()),
            caveats: vec!["not the serving engine".into()],
            ..engine("torch")
        };
        let mut rs = vec![
            report("bf16", "q", &frozen, 0.012),
            report("bf16", "base-fwd", &frozen, 0.008),
            report("bf16", "v", &frozen, 0.016),
            report("bf16", "v", &frozen, 0.0165),
        ];
        (rs[0].candidate_producer, rs[1].candidate_producer) = (Some(forward("org/q@1")), Some(forward("org/base@1")));
        for r in &mut rs {
            r.reference_producer = Some(reference.clone());
        }
        let t = table(rs.clone(), &[]);
        let g = &t.groups[0];
        // The reference's own checkpoint run the other way is a control for that way, not for the reference's.
        assert_eq!((g.reference.identity.as_str(), g.controls.len(), g.floor_kl), ("org/base@1", 1, None));
        let q = &g.arms[0];
        assert_eq!((q.arm.as_str(), q.harness_floor), ("org/q@1", Some(0.008)));
        assert!(q.notes.iter().any(|n| n.contains("caveats: not the serving engine")), "{q:?}");
        assert!(!g.order[0].resolved && g.order[0].reason.contains("same-harness floor of org/q@1 0.0080"));
        assert!(to_markdown(&t).contains("by torch via reference-forward (same-harness floor 0.0080)"));
        // Without the control the engine difference cannot be told apart.
        rs.remove(1);
        let g = &table(rs, &[]).groups[0];
        assert!(g.arms[0].notes.iter().any(|n| n.contains("no same-harness control")), "{:?}", g.arms[0]);
        assert!(!g.order[0].resolved && g.order[0].reason.contains("no same-harness control"));
    }

    #[test]
    fn json_that_is_no_report_is_skipped_and_broken_files_are_listed() {
        let dir = tempfile::tempdir().unwrap();
        let d = dir.path();
        io::write(&d.join("kl.json"), &report("ref", "a", "sha256:00", 0.01)).unwrap();
        for (name, text) in [("array.json", "[1, 2]"), ("record.json", r#"{"schema": "sonde-llm/kl/v1"}"#)] {
            std::fs::write(d.join(name), text).unwrap();
        }
        std::fs::write(d.join("odd.json"), r#"{"schema": 3}"#).unwrap();
        std::fs::write(d.join("broken.json"), "not json").unwrap();
        std::fs::write(d.join("cut.json.gz"), [0x1f, 0x8b, 0x08, 0x00]).unwrap();
        let l = load(&[d.to_path_buf()]).unwrap();
        assert_eq!((l.reports.len(), l.skipped), (1, 3));
        let broken: Vec<(&str, &str)> =
            l.unreadable.iter().map(|u| (&u.path[u.path.len() - 11..], u.error.as_str())).collect();
        assert_eq!(broken.len(), 2, "{broken:?}");
        assert!(broken.iter().all(|(p, e)| !e.contains(p)), "the error repeats the path: {broken:?}");
    }

    #[test]
    fn arm_specs_are_checked() {
        for bad in ["a", "=a1", "a=", "a=a1,,a2"] {
            assert!(Arms::parse(&[bad.to_string()]).is_err(), "{bad}");
        }
        let e = Arms::parse(&["a=x".into(), "b=x".into()]).unwrap_err();
        assert!(e.contains("both"), "{e}");
        assert!(Arms::parse(&["a=x".into(), "a=y".into()]).is_ok());
    }
}
