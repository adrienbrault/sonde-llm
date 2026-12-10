//! Looks and score: after each pair, `verdict` over `RUN/blocks/` in-process, as `verdict --run-dir RUN/blocks` reads
//! it; on a PASS, `score` with the plan's workload. The runner acts on their outcomes and copies their fields; it
//! computes no statistic, decision or ratio of its own.

use std::path::Path;

use serde_json::json;

use super::blocks::write_synced;
use super::{Attempt, Fail, Measured, Runner, Setup, fail, journal};
use crate::bench::receipt::Receipt;
use crate::bench::score::{self, BlockFile, Decision, sha256_bytes};
use crate::bench::verdict::{self, Input, Options, Outcome};

/// A block file as verdict and score read it, with its audit record.
fn input(path: &Path) -> Result<(BlockFile, Input), String> {
    let name = path.display().to_string();
    let bytes = std::fs::read(path).map_err(|e| format!("{name}: {e}"))?;
    let r: Receipt = serde_json::from_slice(&bytes).map_err(|e| format!("{name}: {e}"))?;
    let file = BlockFile {
        path: name.clone(),
        sha256: sha256_bytes(&bytes),
        workload_sha256: r.workload.as_ref().map(|w| w.sha256.clone()),
        prompt_set_sha256: r.prompt_set.as_ref().map(|p| p.sha256.clone()),
    };
    let mut block = r.measure.ok_or_else(|| format!("{name}: not a measure block"))?;
    verdict::read_legacy_misses(&mut block, &r.notes);
    Ok((file, Input { name, block, gpus: r.hardware.gpus, notes: r.notes, tool_build: r.tool_build }))
}

fn options(s: &Setup) -> Options {
    let i = &s.plan.inputs;
    Options { base: i.base.clone(), candidate: Some(i.candidate.clone()), ..Default::default() }
}

impl Runner {
    /// One look: the whole verdict to `RUN/looks/` (private: its notes name paths), its outcome and next to the
    /// journal. Blocks verdict cannot read are refused: `floor_missing` when, across boots, a shape has no usable
    /// boot floor, else `not_comparable`.
    pub(super) fn look(&mut self, s: &Setup) -> Result<(), Fail> {
        let i = &s.plan.inputs;
        let paths = verdict::run_dir_blocks(&self.dir.join("blocks"), &[&i.base, &i.candidate]);
        let read = paths.and_then(|p| p.iter().map(|p| input(p)).collect::<Result<Vec<_>, _>>());
        let (files, inputs): (Vec<_>, Vec<_>) =
            read.map_err(|e| fail("verdict", "not_comparable", e))?.into_iter().unzip();
        let v = verdict::verdict(&inputs, &options(s)).map_err(|e| {
            let floor = verdict::lacks_floor(&inputs, &options(s));
            fail("verdict", if floor { "floor_missing" } else { "not_comparable" }, e)
        })?;
        let bytes = serde_json::to_vec_pretty(&v).unwrap_or_default();
        let file = format!("looks/{}.json", self.j.records.len());
        write_synced(&self.dir.join(&file), &bytes).map_err(|e| fail("verdict", "look_unwritable", e.to_string()))?;
        say!("look: {} pair(s), {}", v.pairs, v.outcome.as_str());
        let rec = json!({"pairs": v.pairs, "outcome": v.outcome.as_str(), "next": v.next, "file": file,
            "sha256": sha256_bytes(&bytes)});
        self.note("look", rec);
        (self.look, self.inputs, self.files) = (Some(v), inputs, files);
        Ok(())
    }

    /// On a PASS, score once with the plan's workload: its output to `RUN/score/` (private), its decision and
    /// `objective_met` to the journal.
    pub(super) fn score(&mut self, s: &Setup) -> Result<(), Fail> {
        if self.scored.is_some() || self.look.as_ref().is_none_or(|v| v.outcome != Outcome::Pass) {
            return Ok(());
        }
        let meta = score::Meta {
            mode: "run-dir".into(),
            files: self.files.clone(),
            profile_source: s.workload_path.display().to_string(),
            profile_sha256: s.plan.inputs.workload_sha256.clone(),
        };
        let created = chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
        let out = score::score(&self.inputs, &options(s), &s.workload, &meta, &created);
        let out = out.map_err(|e| fail("score", "not_comparable", e))?;
        let bytes = serde_json::to_vec_pretty(&out).unwrap_or_default();
        let path = self.dir.join("score").join("workload-score.json");
        write_synced(&path, &bytes).map_err(|e| fail("score", "score_unwritable", e.to_string()))?;
        let met = out.score.as_ref().and_then(|r| r.objective_met);
        say!("score: {}", out.decision.as_str());
        self.note("scored", json!({"decision": out.decision, "objective_met": met, "sha256": sha256_bytes(&bytes)}));
        self.scored = Some(out);
        Ok(())
    }

    /// Qualify-eligible: verdict PASS on a decidable plan, measurement complete, score `decided` or `covered` with
    /// its objective met and no regression.
    pub(super) fn eligible(&self, s: &Setup, m: Measured) -> bool {
        let pass = self.look.as_ref().is_some_and(|v| v.outcome == Outcome::Pass);
        let scored = self.scored.as_ref().is_some_and(|o| {
            let met = o.score.as_ref().is_some_and(|r| r.objective_met == Some(true) && r.regressions.is_empty());
            matches!(o.decision, Decision::Decided | Decision::Covered) && met
        });
        pass && s.plan.decision.readiness == "decidable" && m == Measured::Complete && scored
    }

    /// A pair's cost: the longest pair wall time this run observed (its first block's start to its last block's
    /// journaled end, adopted blocks left out), else the plan's when it prices both arms and two switches; never an
    /// unknown.
    pub(super) fn pair_cost(&self, s: &Setup) -> Option<f64> {
        let (keys, i) = (super::blocks::fold(&self.j.records), &s.plan.inputs);
        let seen = (0..s.pairs as u64).filter_map(|k| {
            let (b, c) = (keys.get(&(i.base.clone(), k))?, keys.get(&(i.candidate.clone(), k))?);
            Some(b.measured_unix_s?.max(c.measured_unix_s?) - b.started_unix_s.min(c.started_unix_s))
        });
        let seen = seen.fold(None, |m: Option<f64>, x| Some(m.map_or(x, |m| m.max(x))));
        let priced = [format!("measurement.{}", i.base), format!("measurement.{}", i.candidate), "switch".into()];
        let plan = priced.iter().zip([1.0, 1.0, 2.0]).map(|(n, x)| Some(x * s.plan.cost(n)?)).sum::<Option<f64>>();
        seen.into_iter().chain(plan).reduce(f64::max)
    }

    /// Seconds since the attempt was opened.
    pub(super) fn spent(&self, a: &Attempt) -> f64 {
        let opened = self.j.records.iter().find(|r| r["kind"] == "attempt_opened" && r["attempt"] == a.n);
        let now = journal::unix_now();
        now - opened.and_then(|r| r["unix_s"].as_f64()).unwrap_or(now)
    }
}
