//! The run's shareable report, `RUN/report.json` and `RUN/report.md`, in a closed vocabulary: arm labels and shape
//! ids from the plan, enums, sha256 values, numbers and journal seqs. Each value is copied by name from the plan, the
//! journal, verdict's `ShapeVerdict` and score's records; free text (failure details, adapter strings, verdict's
//! notes and reasons, paths) stays in the journal and on stderr. Both files pass the hygiene scan before either is
//! written.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Value, json};

use super::journal::{self, State};
use super::{Runner, Setup};
use crate::bench::receipt::VoidKind;
use crate::bench::score::sha256_bytes;
use crate::bench::verdict::ShapeVerdict;
use crate::http::round3;

pub const REPORT_SCHEMA: &str = "sonde-llm/experiment-report/v1";
/// A `request_failed` record's shareable fields: its position, the error's enums, the reply's size and sha256.
const FAILED: &str = "arm block shape phase pass batch stream error_kind status error_category reply_bytes reply_sha256 engine_alive seq";

/// How the run ended, as the report's `status` states it.
pub(super) struct Status {
    pub measurement: &'static str,
    pub stopped_by: Option<&'static str>,
    pub qualification: &'static str,
    pub eligible: bool,
    pub next: Option<&'static str>,
}

/// A value as Markdown shows it: a string bare, null as a dash.
fn t(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => "—".into(),
        Value::Array(a) if a.is_empty() => "none".into(),
        Value::Array(a) => a.iter().map(t).collect::<Vec<_>>().join(", "),
        v => v.to_string(),
    }
}

/// Seconds as minutes, one decimal.
fn min(v: &Value) -> String {
    v.as_f64().map_or("—".into(), |s| format!("{:.1}", s / 60.0))
}

impl Runner {
    fn kind<'a>(&'a self, k: &'a str) -> impl Iterator<Item = &'a Value> + 'a {
        self.j.records.iter().filter(move |r| r["kind"] == k)
    }

    /// `measure` or `qualify`: what the attempt was opened for.
    fn purpose(&self, attempt: &Value) -> &str {
        let opened = self.kind("attempt_opened").find(|r| r["attempt"] == *attempt);
        opened.and_then(|r| r["purpose"].as_str()).unwrap_or("measure")
    }

    /// Actual against estimated: per plan component, the actual seconds of what the measuring attempts ran (blocks
    /// from their own start and end, boots and switches under the component they were priced as, from their verb's
    /// wall time less the acquisition wait, restores from theirs) beside the component's seconds times that count. An
    /// unknown estimate stays out of the delta. A qualify attempt's boot and restore join the children on
    /// qualification's own line.
    fn minutes(&self, s: &Setup) -> Value {
        let mut rows: BTreeMap<String, (usize, f64, Option<f64>)> = BTreeMap::new();
        let mut add = |name: &str, actual: f64, ready: Option<f64>| {
            let row = rows.entry(name.into()).or_insert((0, 0.0, Some(0.0)));
            (row.0, row.1, row.2) = (row.0 + 1, row.1 + actual, row.2.zip(ready).map(|(a, b)| a + b));
        };
        for b in self.inputs.iter().map(|x| &x.block) {
            add(&format!("measurement.{}", b.arm), b.ended_unix_s - b.started_unix_s, None);
        }
        let wall = |r: &Value| r["wall_s"].as_f64().unwrap_or(0.0);
        let (mut waited, mut qualification) = (0.0, self.kind("qualify_step").map(wall).fold(0.0, |a, b| a + b));
        for r in self.kind("arm_ready").chain(self.kind("restore_finished")) {
            waited += r["waited_s"].as_f64().unwrap_or(0.0);
            match r["priced"].as_str() {
                _ if self.purpose(&r["attempt"]) == "qualify" => qualification += wall(r),
                Some(priced) => add(priced, wall(r), r["ready_s"].as_f64()),
                None => add("restore", wall(r), None),
            }
        }
        let rows: Vec<Value> = rows
            .into_iter()
            .map(|(name, (count, actual, ready))| {
                let c = s.plan.estimate.components.iter().find(|c| c.name == name);
                let estimate = c.and_then(|c| c.seconds).map(|x| round3(x * count as f64));
                let ready = ready.filter(|_| name.starts_with("boot.")).map(round3);
                json!({"step": name, "count": count, "actual_s": round3(actual), "ready_s": ready,
                    "estimate_s": estimate, "label": c.map_or("unknown", |c| c.label.as_str()),
                    "delta_s": estimate.map(|e| round3(actual - e))})
            })
            .collect();
        let delta = rows.iter().filter_map(|r| r["delta_s"].as_f64()).fold(0.0, |a, b| a + b);
        let total =
            |t: &super::TotalView| json!({"known_s": t.known_s, "unknown": t.unknown, "lower_bound": t.lower_bound});
        let e = &s.plan.estimate;
        json!({"rows": rows, "delta_s": round3(delta), "waited_s": round3(waited), "qualification_s": round3(qualification),
            "plan": {"pairs_low": e.pairs_low, "low": total(&e.low), "pairs_high": e.pairs_high, "high": total(&e.high)}})
    }

    /// A shape's void cells among the paired blocks: arm, block and the block's `void_kind` (null in a block written
    /// before it), and for a partial one its passes observed and required.
    fn voids(&self, s: &Setup, x: &ShapeVerdict) -> Vec<Value> {
        let (i, v) = (&s.plan.inputs, &x.void);
        let arms = [("base", &i.base, &v.base), ("candidate", &i.candidate, &v.candidate)];
        let cells = arms.into_iter().flat_map(|(arm, label, ks)| ks.iter().map(move |k| (arm, label, *k)));
        cells
            .map(|(arm, label, k)| {
                let block = self.inputs.iter().find(|n| n.block.arm == *label && n.block.block == k);
                let m = block.and_then(|n| n.block.shape(&x.id));
                let partial = m.filter(|m| m.void_kind == Some(VoidKind::Partial));
                json!({"arm": arm, "block": k, "void_kind": m.and_then(|m| m.void_kind),
                    "observed": partial.and_then(|m| m.summary.as_ref()).map(|x| x.passes),
                    "required": partial.map(|m| m.shape.passes)})
            })
            .collect()
    }

    pub(super) fn report(&self, s: &Setup, st: &Status) -> Value {
        let i = &s.plan.inputs;
        let arm = |label: &String| {
            let ready: Vec<&Value> = self
                .kind("arm_ready")
                .filter(|r| r["arm"] == label.as_str() && self.purpose(&r["attempt"]) == "measure")
                .collect();
            let boots: BTreeSet<&str> = ready.iter().filter_map(|r| r["boot_id"].as_str()).collect();
            let last = ready.last();
            let mut v = json!({"label": label, "image_digest": last.map(|r| &r["image_digest"]),
                "argv_sha256": last.map(|r| &r["argv_sha256"]), "boots": boots.len()});
            // Forced values no reading confirmed: a count, as parameter names are not the report's vocabulary.
            let mine = self.kind("forced_unconfirmed").filter(|r| r["arm"] == label.as_str());
            let open: BTreeSet<&str> =
                mine.flat_map(|r| r["params"].as_array().into_iter().flatten().filter_map(Value::as_str)).collect();
            if !open.is_empty() {
                v["forced_unconfirmed"] = open.len().into();
            }
            v
        };
        let coverage = match self.scored.as_ref().and_then(|o| o.coverage.as_ref()) {
            Some(c) => {
                json!({"source": "score", "status": c.status, "share": c.share, "uncovered_shapes": c.uncovered_shapes})
            }
            None => {
                let c = &s.plan.coverage;
                json!({"source": "plan", "status": c.status, "share": c.share, "uncovered_shapes": c.uncovered})
            }
        };
        let look = self.look.as_ref();
        let verdict = look.map(|v| {
            let shapes: Vec<Value> = v
                .shapes
                .iter()
                .map(|x| {
                    json!({"id": x.id, "statistic": x.statistic, "margin": x.margin, "decision": x.decision,
                        "all_pairs": x.all_pairs, "void": {"base": x.void.base, "candidate": x.void.candidate},
                        "voids": self.voids(s, x), "pairs_to_decide": x.pairs_to_decide})
                })
                .collect();
            json!({"outcome": v.outcome.as_str(), "design": v.design, "pairs": v.pairs, "shapes": shapes})
        });
        // A guard verdict has not decided is `not_decided`, never dropped.
        let guards: Vec<Value> = (s.plan.cells.iter().filter(|c| c.guard))
            .map(|c| {
                let x = look.and_then(|v| v.shapes.iter().find(|x| x.id == c.shape)).and_then(|x| x.decision);
                json!({"shape": c.shape, "decision": x.map_or("not_decided", |d| d.decision.as_str())})
            })
            .collect();
        let score = self.scored.as_ref().map(|o| {
            let mut v = o.score.as_ref().map_or(json!({}), |r| {
                json!({"covered_saved_s_per_request_hour": r.covered_saved_s_per_request_hour,
                    "lower_bound": r.lower_bound, "upper_bound": r.upper_bound, "credible_positive": r.credible_positive,
                    "paired_only": r.paired_only, "boot_floor_excluded": r.boot_floor_excluded,
                    "objective_met": r.objective_met, "regressions": r.regressions})
            });
            v["decision"] = o.decision.as_str().into();
            v
        });
        // Each attempt's state as the journal folds it: a cleanup a later reconcile cleared is closed, not outstanding.
        let attempts: Vec<Value> = journal::attempts(&self.j.records)
            .unwrap_or_default()
            .iter()
            .map(|a| {
                let mine = |k: &'static str| self.kind(k).filter(move |r| r["attempt"] == a.n);
                let failure =
                    mine("failure").next().map(|r| json!({"phase": r["phase"], "kind": r["failure"], "seq": r["seq"]}));
                let (restore, out) = match &a.state {
                    State::Closed(x) => (Some(x), None),
                    State::Outstanding(x) => {
                        (Some(x), Some(json!({"reason": x, "seq": mine("attempt_outstanding").last().map(|r| &r["seq"])})))
                    }
                    _ => (None, None),
                };
                let aside: Vec<Value> = mine("block_set_aside")
                    .map(|r| json!({"arm": r["arm"], "block": r["block"], "reason": r["reason"], "seq": r["seq"]}))
                    .collect();
                // Named fields only: the reply's text and the request id stay in the journal.
                let failed: Vec<Value> = mine("request_failed")
                    .map(|r| Value::Object(FAILED.split(' ').map(|k| (k.to_string(), r[k].clone())).collect()))
                    .collect();
                json!({"attempt": a.n, "purpose": self.purpose(&a.n.into()), "failure": failure, "restore": restore,
                    "route_verified": mine("attempt_closed").last().map(|r| &r["route_verified"]),
                    "target_image_digest": mine("restore_finished").last().map(|r| &r["reply"]["route_target"]["image_digest"]),
                    "outstanding": out, "set_aside": aside, "request_failed": failed})
            })
            .collect();
        // The first judgement, which is final; else why this run stopped before one.
        let qualification = match (self.kind("qualified").next(), self.aborted) {
            (Some(r), _) => Some(json!({"status": r["status"], "attempt": r["attempt"], "seq": r["seq"],
                "gate_exit": r["gate_exit"], "gate_report_sha256": r["gate_report_sha256"], "bench_exit": r["bench_exit"],
                "receipt_sha256": r["receipt_sha256"], "publishable": r["publishable"]})),
            (None, Some(why)) => {
                let at = self.kind("failure").filter(|r| r["failure"] == why).last();
                Some(json!({"status": "not_run", "reason": why, "attempt": at.map(|r| &r["attempt"]),
                    "seq": at.map(|r| &r["seq"])}))
            }
            (None, None) => None,
        };
        let outstanding = attempts.iter().filter(|a| !a["outstanding"].is_null()).count();
        let labels = match st.next {
            Some("qualify") => vec![&i.candidate],
            Some("clear_cleanup") | None => vec![],
            Some(_) => vec![&i.base, &i.candidate],
        };
        let kept_down = attempts.last().is_some_and(|a| a["restore"] == "kept_down");
        let mut status = json!({"measurement": st.measurement, "stopped_by": st.stopped_by,
            "verdict": look.map(|v| v.outcome.as_str()), "qualification": st.qualification,
            "restoration": attempts.last().map(|a| &a["restore"]), "outstanding": outstanding});
        if kept_down {
            status["kept_down"] = true.into();
        }
        json!({"schema": REPORT_SCHEMA, "coverage": coverage, "readiness": s.plan.decision.readiness,
            "plan_sha256": self.j.header()["plan_sha256"], "eligible": st.eligible,
            "status": status,
            "next": st.next.map(|n| json!({"action": n, "labels": labels})),
            "baseline": arm(&i.base), "candidate": arm(&i.candidate), "verdict": verdict, "guards": guards,
            "score": score, "minutes": self.minutes(s), "attempts": attempts, "qualification": qualification})
    }

    /// Both report files, or neither: an earlier report never stands for this run, and a file the hygiene scan
    /// matches is withheld (named on stderr).
    pub(super) fn write_report(&mut self, s: &Setup, st: &Status) {
        let report = self.report(s, st);
        let md = markdown(&report);
        let paths = [self.dir.join("report.json"), self.dir.join("report.md")];
        for p in &paths {
            let _ = std::fs::remove_file(p);
        }
        let Ok(rules) = crate::hygiene::rules(None) else { return tell!("report withheld: no hygiene rules") };
        let md_hit = md.lines().find_map(|l| rules.iter().find(|r| r.re.is_match(l))).map(|r| r.label.clone());
        let json = crate::hygiene::shareable_json(&report, &rules).and_then(|b| md_hit.map_or(Ok(b), Err));
        let written = json.map_err(|label| format!("it matches the {label} rule")).and_then(|bytes| {
            let md = md.into_bytes();
            let write = |p: &std::path::Path, b: &[u8]| super::blocks::write_synced(p, b).map_err(|e| e.to_string());
            let tmp_json = self.dir.join("report.json.tmp");
            let tmp_md = self.dir.join("report.md.tmp");
            let res = write(&tmp_json, &bytes)
                .and_then(|()| write(&tmp_md, &md))
                .and_then(|()| std::fs::rename(&tmp_json, &paths[0]).map_err(|e| e.to_string()))
                .and_then(|()| std::fs::rename(&tmp_md, &paths[1]).map_err(|e| e.to_string()));
            if res.is_err() {
                let _ = std::fs::remove_file(&tmp_json);
                let _ = std::fs::remove_file(&tmp_md);
                for p in &paths {
                    let _ = std::fs::remove_file(p);
                }
            }
            res.map(|()| (sha256_bytes(&bytes), sha256_bytes(&md)))
        });
        match written {
            Ok((json, md)) => {
                say!("report: report.json, report.md");
                self.note("report_written", json!({"json_sha256": json, "md_sha256": md}));
            }
            Err(why) => tell!("report withheld: {why}"),
        }
    }
}

/// A Markdown table: its header, then a row per item.
fn table(md: &mut Vec<String>, head: &[&str], rows: impl Iterator<Item = Vec<String>>) {
    md.push(format!("| {} |\n|{}", head.join(" | "), "---|".repeat(head.len())));
    md.extend(rows.map(|r| format!("| {} |", r.join(" | "))));
}

/// Fields of `v` by name, as Markdown shows them.
fn cells(v: &Value, keys: &[&str]) -> Vec<String> {
    keys.iter().map(|k| t(&v[*k])).collect()
}

/// The report in Markdown, read from its own JSON: coverage first, then status, arms, verdict, guards, score and
/// minutes. Attempts and the qualification's record are in report.json.
fn markdown(r: &Value) -> String {
    let (c, st, n, each) =
        (&r["coverage"], &r["status"], &r["next"], |v: &Value| v.as_array().cloned().unwrap_or_default());
    let stopped = st["stopped_by"].as_str().map_or(String::new(), |b| format!(" ({b})"));
    let why = r["qualification"]["reason"].as_str().map_or(String::new(), |b| format!(" ({b})"));
    let [cs, cso, csh, cu] = [&c["status"], &c["source"], &c["share"], &c["uncovered_shapes"]].map(t);
    let [m, v, q, rs, o] = ["measurement", "verdict", "qualification", "restoration", "outstanding"].map(|k| t(&st[k]));
    let mut md = vec![
        format!("coverage: {cs} ({cso}), share {csh}, uncovered: {cu}\n\n# Experiment report\n"),
        format!("- measurement {m}{stopped}, verdict {v}, qualification {q}{why}, restoration {rs}, outstanding {o}"),
        format!(
            "- plan {} ({}), eligible for qualification: {}",
            t(&r["readiness"]),
            t(&r["plan_sha256"]),
            r["eligible"]
        ),
        format!("- next: {} {}\n", t(&n["action"]), t(&n["labels"])),
    ];
    let arms = ["baseline", "candidate"]
        .map(|a| [vec![a.to_string()], cells(&r[a], &["label", "image_digest", "argv_sha256", "boots"])].concat());
    table(&mut md, &["arm", "label", "image digest", "argv sha256", "boots"], arms.into_iter());
    let open = ["baseline", "candidate"].map(|a| r[a]["forced_unconfirmed"].as_u64().map(|n| format!("{a} {n}")));
    let open: Vec<String> = open.into_iter().flatten().collect();
    if !open.is_empty() {
        md.push(format!("\nforced values unconfirmed: {}", open.join(", ")));
    }
    for f in each(&r["attempts"]).iter().flat_map(|a| each(&a["request_failed"])) {
        let fields: Vec<String> = FAILED.split(' ').map(|k| format!("{k} {}", t(&f[k]))).collect();
        md.push(format!("\nrequest failed: {}", fields.join(", ")));
    }
    if let Some(v) = r["verdict"].as_object() {
        md.push(format!("\n## Verdict: {} ({}, {} pairs)\n", t(&v["outcome"]), t(&v["design"]), t(&v["pairs"])));
        let look = |l: &Value| l["decision"].as_str().map_or("—".into(), |d| format!("{d} ({} pairs)", l["pairs"]));
        let head =
            ["shape", "statistic", "margin", "decision", "all pairs", "void base", "void candidate", "pairs to decide"];
        table(
            &mut md,
            &head,
            each(&v["shapes"]).into_iter().map(|x| {
                let (void, ptd) = (cells(&x["void"], &["base", "candidate"]), t(&x["pairs_to_decide"]));
                [
                    cells(&x, &["id", "statistic", "margin"]),
                    vec![look(&x["decision"]), look(&x["all_pairs"])],
                    void,
                    vec![ptd],
                ]
                .concat()
            }),
        );
        for x in each(&v["shapes"]) {
            for d in each(&x["voids"]).into_iter().filter(|d| d["void_kind"] == "partial") {
                let [arm, block, observed, required] = ["arm", "block", "observed", "required"].map(|k| t(&d[k]));
                md.push(format!("\npartial: {} {arm} block {block}, {observed}/{required} passes", t(&x["id"])));
            }
        }
    }
    let guards: Vec<String> =
        each(&r["guards"]).iter().map(|g| format!("{} {}", t(&g["shape"]), t(&g["decision"]))).collect();
    md.push(format!("\nguards: {}", if guards.is_empty() { "none".into() } else { guards.join(", ") }));
    if let sc @ Value::Object(_) = &r["score"] {
        let keys =
            ["covered_saved_s_per_request_hour", "lower_bound", "upper_bound", "credible_positive", "objective_met"];
        let [saved, lo, hi, cp, met] = keys.map(|k| t(&sc[k]));
        let [po, bf, re] = ["paired_only", "boot_floor_excluded", "regressions"].map(|k| t(&sc[k]));
        md.push(format!(
            "\n## Score: {}\n\nsaved request-seconds per request-hour {saved} [{lo}, {hi}], credible positive {cp}, \
             objective met {met}, paired only {po}, boot floor excluded {bf}, regressions: {re}",
            t(&sc["decision"])
        ));
    }
    let mm = &r["minutes"];
    md.push("\n## Minutes, actual vs estimated\n".into());
    table(
        &mut md,
        &["step", "count", "actual", "boot ready", "estimated", "delta"],
        each(&mm["rows"]).into_iter().map(|row| {
            let estimate = match (&row["estimate_s"], row["label"].as_str()) {
                (Value::Null, _) => "estimate unknown".into(),
                (e, Some("lower_bound")) => format!(">= {}", min(e)),
                (e, _) => min(e),
            };
            let [a, rd, d] = [&row["actual_s"], &row["ready_s"], &row["delta_s"]].map(min);
            vec![t(&row["step"]), t(&row["count"]), a, rd, estimate, d]
        }),
    );
    md.push(format!("\ndelta over known estimates: {} min", min(&mm["delta_s"])));
    md.push(format!("waited for the host: {} min", min(&mm["waited_s"])));
    md.push(format!("qualification: {} min", min(&mm["qualification_s"])));
    md.join("\n") + "\n"
}
