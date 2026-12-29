use super::*;

pub(super) fn measured<'a>(b: &'a Block, id: &str) -> &'a MeasuredShape {
    b.shape(id).expect("comparable() checked every block measures every shape")
}

pub(super) fn summary<'a>(b: &'a Block, id: &str) -> &'a ShapeSummary {
    measured(b, id).summary.as_ref().expect("comparable() checked every shape has a summary")
}

/// Why this block's cell for the shape is void, when it is: a disturbance measure retried and could not better.
pub(super) fn void_reason<'a>(b: &'a Block, id: &str) -> Option<&'a str> {
    b.shape(id).and_then(|m| m.void.as_deref())
}

/// The block indices whose cells for this shape are not void in either arm: the pairs a look may read.
pub(super) fn live_pairs(a: &Arms, id: &str) -> Vec<usize> {
    (0..a.pairs).filter(|&k| void_reason(a.base[k], id).is_none() && void_reason(a.cand[k], id).is_none()).collect()
}

/// The block indices whose cell for this shape is void, per arm, among the paired blocks.
pub(super) fn void_blocks(a: &Arms, id: &str) -> ByArm<Vec<u32>> {
    let pick = |arm: &[&Block]| -> Vec<u32> {
        (0..a.pairs).filter(|&k| void_reason(arm[k], id).is_some()).map(|k| k as u32).collect()
    };
    ByArm { base: pick(&a.base), candidate: pick(&a.cand) }
}

pub(super) fn no_voids(v: &ByArm<Vec<u32>>) -> bool {
    v.base.is_empty() && v.candidate.is_empty()
}

/// ln(decode time / its stall-free time) over these blocks: each pass's gaps at their mean, against the same gaps at
/// the mean without stalls.
pub(super) fn stall_cost(blocks: &[&Block], id: &str) -> f64 {
    let (mut total, mut steady) = (0.0, 0.0);
    for p in blocks.iter().flat_map(|b| &measured(b, id).passes).filter_map(|p| p.stats.as_ref()) {
        total += f64::from(p.gaps) * p.step_ms;
        steady += f64::from(p.gaps) * p.step_ms_ex_stalls;
    }
    if total > 0.0 && steady > 0.0 { (total / steady).ln() } else { 0.0 }
}

pub(super) fn flags(blocks: &[&Block], id: &str) -> Vec<String> {
    // A void cell's frames are not evidence for the statistic, in either read: only the kept summaries of the void
    // pairs enter the shadow.
    blocks
        .iter()
        .filter(|b| void_reason(b, id).is_none())
        .flat_map(|b| measured(b, id).flags.iter().filter(|f| f.as_str() != FLAG_SHORT_OVERLAP).cloned())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

/// Per-pair log ratios of one summary field.
pub(super) fn ratios(
    a: &Arms,
    id: &str,
    field: impl Fn(&ShapeSummary) -> f64,
    faster: Faster,
) -> Result<Vec<f64>, String> {
    (0..a.pairs)
        .map(|k| {
            let (b, c) = (field(summary(a.base[k], id)), field(summary(a.cand[k], id)));
            speed_log_ratio(b, c, faster).ok_or_else(|| {
                format!("block {k}, shape {id}: a non-positive value ({b} against {c}) cannot be compared")
            })
        })
        .collect()
}

/// The first block (by index, then start time) whose frames carry a flag for this shape, other than `chance` ones.
pub(super) fn first_flagged(a: &Arms, id: &str, chance: &[String]) -> Option<Switch> {
    let real = |b: &Block| -> Vec<String> {
        measured(b, id)
            .flags
            .iter()
            .filter(|f| !chance.contains(f) && f.as_str() != FLAG_SHORT_OVERLAP)
            .cloned()
            .collect()
    };
    a.base
        .iter()
        .chain(&a.cand)
        .filter(|b| void_reason(b, id).is_none() && !real(b).is_empty())
        .min_by(|x, y| x.block.cmp(&y.block).then(x.started_unix_s.total_cmp(&y.started_unix_s)))
        .map(|b| Switch { arm: b.arm.clone(), block: b.block, flags: real(b) })
}

/// A block's share of double gaps for this shape, pooled over its passes.
pub(super) fn skipped_share(b: &Block, id: &str) -> f64 {
    pooled_double_share(measured(b, id).passes.iter().filter_map(|p| p.stats.as_ref())).unwrap_or(0.0)
}

/// Whether `more`'s skipped-frame share credibly exceeds `less`'s, block pair by block pair (one index, one prompt
/// set): a held-back frame recurs where the same text comes back, so double gaps cluster by prompt set and the gaps
/// are not independent samples. Under two pairs the flag is taken as given.
pub(super) fn skips_more(more: &[&Block], less: &[&Block], pairs: usize, id: &str) -> bool {
    let d: Vec<f64> = (0..pairs).map(|k| skipped_share(more[k], id) - skipped_share(less[k], id)).collect();
    credibly_positive(&d).unwrap_or(true)
}

/// `rule` decides the shape (with the boot floor across boots); `same` is the rule within one boot, for tokens per
/// step.
#[allow(clippy::too_many_arguments)]
pub(super) fn shape_verdict(
    id: &str,
    cfg: &VerdictConfig,
    rule: &Rule,
    same: &Rule,
    class: ChangeClass,
    metric: Option<MetricOverride>,
    a: &Arms,
    include_void: bool,
    auto_step: bool,
) -> Result<ShapeVerdict, String> {
    // Frames flags come from non-void blocks in both reads: a cell voided for a disturbance cannot switch the
    // statistic, and its kept summary is the only evidence the shadow takes from it.
    let fl = ByArm { base: flags(&a.base, id), candidate: flags(&a.cand, id) };
    // Void cells are not evidence for the statistic: the reported read uses the pairs and blocks that remain. The
    // shadow read (`include_void`) keeps their summaries, so a dropped pair can only ever refuse a PASS, never add one.
    let reads = if include_void { (0..a.pairs).collect::<Vec<_>>() } else { live_pairs(a, id) };
    let p = Arms {
        base: reads.iter().map(|&k| a.base[k]).collect(),
        cand: reads.iter().map(|&k| a.cand[k]).collect(),
        pairs: reads.len(),
    };
    // A skipped-frames flag is real only where the flagged arm skips more than the other beyond chance: a loaded host
    // scatters a few double gaps over every arm.
    let skipped = |f: &Vec<String>| f.iter().any(|x| x == FLAG_SKIPPED);
    let (sb, sc) = (skipped(&fl.base), skipped(&fl.candidate));
    let real = (sc && skips_more(&p.cand, &p.base, p.pairs, id)) || (sb && skips_more(&p.base, &p.cand, p.pairs, id));
    let chance_flags: Vec<String> = if (sb || sc) && !real { vec![FLAG_SKIPPED.into()] } else { Vec::new() };
    let mean_share = |x: &[&Block]| mean(&x.iter().map(|b| skipped_share(b, id)).collect::<Vec<_>>());
    let shares = (sb || sc)
        .then(|| mean_share(&p.base).zip(mean_share(&p.cand)).map(|(base, candidate)| ByArm { base, candidate }))
        .flatten();
    let any: Vec<&String> = fl
        .base
        .iter()
        .chain(&fl.candidate)
        .filter(|f| !chance_flags.contains(f))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    // Explicit `--metric` overrides everything; otherwise flagged frames fall back to decode rate (frames may not be
    // engine steps) even when `auto_step` is active; otherwise automatic step time (every block carries
    // telemetry.step_ms) decides on stall-free step time, or the class default applies.
    let (statistic, statistic_reason) = if let Some(m) = metric.filter(|_| !auto_step) {
        match m {
            MetricOverride::StepMs => (Statistic::StepMsExStalls, "--metric step-ms".to_string()),
            MetricOverride::EngineStepMs => (Statistic::EngineStepMs, "--metric engine-step-ms".to_string()),
            MetricOverride::DecodeTokS => (Statistic::DecodeTokS, "--metric decode-tok-s".to_string()),
            MetricOverride::Ttft => (Statistic::TtftSP50, "--metric ttft".to_string()),
        }
    } else if !any.is_empty() {
        let names = any.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", ");
        (Statistic::DecodeTokS, format!("frames flagged {names}: frames may not be steps"))
    } else if auto_step {
        (
            Statistic::StepMsExStalls,
            "auto: paired blocks carry telemetry.step_ms; step time decides (lower is better)".to_string(),
        )
    } else {
        match class {
            ChangeClass::Identical => (Statistic::StepMsExStalls, "class identical".to_string()),
            ChangeClass::Numerics => (Statistic::DecodeTokS, "class numerics".to_string()),
            // A kernel or graph change: step time decides, with acceptance reported apart and a judged KL report
            // gating a PASS.
            ChangeClass::Kernel => (Statistic::StepMsExStalls, "class kernel".to_string()),
        }
    };
    let reads_step = auto_step || (metric.is_none() && matches!(class, ChangeClass::Identical | ChangeClass::Kernel));
    // Step time is read until a flag appears; one that appears after block 0 changes every look.
    let switched = reads_step.then(|| first_flagged(a, id, &chance_flags)).flatten().filter(|f| f.block > 0);
    let d: Vec<f64> = (0..p.pairs)
        .map(|k| {
            let b = statistic.of_block(p.base[k], id)?;
            let c = statistic.of_block(p.cand[k], id)?;
            speed_log_ratio(b, c, statistic.faster()).ok_or_else(|| {
                format!("block {k}, shape {id}: a non-positive value ({b} against {c}) cannot be compared")
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let gain_shape = cfg.gain_shapes.iter().any(|g| g == id);
    let decision = if gain_shape { rule.seeking_gain(&d) } else { rule.sequential(&d) };
    let cap = |x: &[f64]| x[..x.len().min(rule.max_pairs())].to_vec();
    let capped = &cap(&d);
    let tps_all = ratios(&p, id, |s| s.tokens_per_step, Faster::Higher)?;
    let tps = cap(&tps_all);
    let step = mean(&ratios(&p, id, |s| s.step_ms_ex_stalls, Faster::Lower)?);
    let tokens_per_step = mean(&tps_all);
    let decode_logs: Option<Vec<f64>> = (0..p.pairs)
        .map(|k| {
            speed_log_ratio(summary(p.base[k], id).decode_tok_s, summary(p.cand[k], id).decode_tok_s, Faster::Higher)
        })
        .collect();
    let decode = decode_logs.as_ref().and_then(|d| mean(d));
    let pct = |x: Option<f64>| x.map(|v| (v.exp() - 1.0) * 100.0);
    // An estimate only while the deciding statistic is still undecided (a frozen decision is not reopened).
    let pairs_to_decide = match decision.map(|l| l.decision) {
        None | Some(Decision::Undecided) => paired_summary(capped).and_then(|s| rule.pairs_to_decide(&s)),
        _ => None,
    };
    let (pb, pc) = (&p.base, &p.cand);
    let stalls = |x: &[&Block]| x.iter().map(|b| u64::from(summary(b, id).stalls)).sum::<u64>();
    let floor = cfg.boot_floors.get(id).filter(|_| rule.boot_floor() > 0.0);
    // Under the guard, or for a kernel change, stepped time decides while interpolation cannot see a net decode loss;
    // the decode-rate look refuses a PASS on a credible regression past the margin. When `--metric step-ms` or
    // `engine-step-ms` is explicit, step time decides directly without decode-rate/acceptance masking wins. Automatic
    // step time still records the look so a loss past the guard margin can refuse a PASS.
    let decode_rate = if auto_step && statistic == Statistic::StepMsExStalls {
        decode_logs.as_ref().and_then(|d| rule.look(&cap(d)).map(LookRecord::from))
    } else if !auto_step
        && metric.is_none_or(|m| !m.is_step_time())
        && (cfg.guard || class == ChangeClass::Kernel)
        && statistic == Statistic::StepMsExStalls
    {
        rule.look(&cap(&ratios(&p, id, |s| s.decode_tok_s, Faster::Higher)?)).map(LookRecord::from)
    } else {
        None
    };
    let c = measured(a.base[0], id).shape.concurrency;
    let max_clocks = pb
        .iter()
        .chain(pc.iter())
        .flat_map(|b| {
            b.shape(id).into_iter().flat_map(|m| m.passes.iter().filter_map(|p| p.stats.as_ref().map(|s| s.clocks)))
        })
        .max()
        .unwrap_or(1)
        .clamp(1, c);
    Ok(ShapeVerdict {
        id: id.into(),
        concurrency: c,
        statistic,
        statistic_reason,
        switched,
        margin: rule.margin(),
        boot_floor: floor.map(|f| FloorUsed { sd: f.sd, boots: f.boots, bound: rule.boot_floor() }),
        gain_shape,
        decision: decision.map(LookRecord::from),
        all_pairs: rule.look(capped).map(LookRecord::from),
        lag1: lag1_autocorrelation(&d),
        step,
        tokens_per_step,
        decode,
        step_pct: pct(step),
        tokens_per_step_pct: pct(tokens_per_step),
        decode_pct: pct(decode),
        pairs_to_decide,
        step_with_stalls: mean(&cap(&ratios(&p, id, |s| s.step_ms, Faster::Lower)?)),
        acceptance: reads_step.then(|| same.look(&tps).map(LookRecord::from)).flatten(),
        decode_rate,
        stalls: ByArm { base: stalls(pb), candidate: stalls(pc) },
        max_clocks,
        stall_cost: ByArm { base: stall_cost(pb, id), candidate: stall_cost(pc, id) },
        void: void_blocks(a, id),
        flags: fl,
        chance_flags,
        skipped_share: shares,
        d,
    })
}

pub(super) fn pct(x: f64) -> String {
    format!("{:+.2} %", x * 100.0)
}

/// The outcome from the shapes' decisions, what refuses a PASS, the same-arm controls once the outcome is otherwise
/// final, and the next pair while it is not.
pub(super) fn decide(v: &mut Verdict, cfg: &VerdictConfig, a: &Arms, shadows: &[ShapeVerdict]) -> Result<(), String> {
    let n = v.pairs;
    let decision = |s: &ShapeVerdict| s.decision.map(|l| l.decision);
    // A look can still help a shape while its live pairs are under the cap and the loop can physically add a pair:
    // voids shorten a shape's looks, but a permanently voiding arm must not be asked for pairs past the cap forever.
    let can_look = |s: &ShapeVerdict| s.d.len() < cfg.max_pairs && n < cfg.max_pairs;
    let mut void = Vec::new();
    let mut blockers = Vec::new();
    for s in &v.shapes {
        // A frozen flat or gain that every pair so far calls a regression is a contradiction, not a decision.
        if let (Some(f), Some(all)) = (s.decision, s.all_pairs)
            && matches!(f.decision, Decision::Flat | Decision::Gain)
            && all.decision == Decision::Regression
        {
            void.push(format!(
                "{}: {} frozen at {} pairs, but all {} pairs say regression ({} ±{:.2} %)",
                s.id,
                f.decision,
                f.pairs,
                all.pairs,
                pct(all.mean),
                all.half_width * 100.0
            ));
        }
        if v.design == Design::OneBootPerArm
            && let Some(reason) = floor_calibration_mismatch(&s.id, cfg, s.statistic, a.base[0], a.base[0])
        {
            void.push(reason);
        }
        // A cell whose every timed request prefilled against one that read its prefix is no speed difference: the
        // shape decides neither a gain nor a loss.
        let off = |b: &Block| b.shape(&s.id).and_then(|m| m.prefix).is_some_and(|p| p.cache_off);
        let split: Vec<String> =
            (0..a.pairs).filter(|&k| off(a.base[k]) != off(a.cand[k])).map(|k| k.to_string()).collect();
        if !split.is_empty() {
            void.push(format!(
                "{}: prefix_regime_mismatch in block(s) {}: one arm's timed passes read no cached prefix (prefix cache \
                 off or every prompt evicted) and the other's did not record that regime, so the two arms' timed \
                 passes cannot be taken to include the same prefill",
                s.id,
                split.join(", ")
            ));
        }
        blockers.extend(pass_blockers(s, s.d.len(), cfg.guard, v.class, v.metric, v.auto_step));
        // A disturbance the candidate causes cannot be dropped without the change being blamed.
        let (bv, cv) = (s.void.base.len(), s.void.candidate.len());
        if cv > bv {
            blockers.push(format!(
                "{}: the candidate voided {cv} pair(s), the base {bv}: a disturbance the change causes cannot be \
                 dropped without the change being blamed (re-measure the candidate's block or narrow the shape)",
                s.id
            ));
        }
        // Decode rate already decides a flagged shape, so under the guard a flag only the candidate carries is said,
        // not refused; its tokens per step are a guard check, not a test of identity.
        if cfg.guard {
            v.warnings.extend(candidate_only_flags(s));
        } else if v.class == ChangeClass::Identical
            && let Some(acc) = s.acceptance.filter(|l| matches!(l.decision, Decision::Gain | Decision::Regression))
        {
            v.warnings.push(format!(
                "{}: tokens per step moved under class identical ({} ±{:.2} %, {}): the change may not be identical; \
                 a numerics comparison decides on decode rate",
                s.id,
                pct(acc.mean),
                acc.half_width * 100.0,
                acc.decision
            ));
        }
    }
    blockers.extend(order_blockers(v, a));
    let ids = |pick: &dyn Fn(&ShapeVerdict) -> bool| {
        v.shapes.iter().filter(|s| pick(s)).map(|s| s.id.clone()).collect::<Vec<_>>()
    };
    let regressions = ids(&|s| decision(s) == Some(Decision::Regression));
    let pending: Vec<&ShapeVerdict> =
        v.shapes.iter().filter(|s| matches!(decision(s), None | Some(Decision::Undecided))).collect();
    // Class identical decides on step time, so tokens per step must show no loss before a PASS: more pairs can settle
    // an undecided look. The guard asks only for no credible loss, and explicit `--metric step-ms` / `engine-step-ms`
    // (NOT automatic `auto_step`) decides directly on step time without speculative acceptance variance stalling on MORE.
    let explicit_step_override = !v.auto_step && v.metric.is_some_and(MetricOverride::is_step_time);
    let unsettled: Vec<&ShapeVerdict> = v
        .shapes
        .iter()
        .filter(|s| {
            matches!(decision(s), Some(Decision::Flat | Decision::Gain))
                && v.class == ChangeClass::Identical
                && !cfg.guard
                && !explicit_step_override
                && s.acceptance.is_none_or(|l| l.decision == Decision::Undecided)
        })
        .collect();
    let acceptance_note = |s: &ShapeVerdict| {
        s.acceptance.map_or_else(String::new, |l| format!(" ({} ±{:.2} %)", pct(l.mean), l.half_width * 100.0))
    };
    let acceptance_pairs = |s: &ShapeVerdict| s.acceptance.map_or(s.d.len(), |l| l.pairs);
    let gained = v.shapes.iter().any(|s| s.gain_shape && decision(s) == Some(Decision::Gain));
    // Gain shapes keep looking past flat until one gains, while looks remain.
    let seeking = !cfg.gain_shapes.is_empty()
        && !gained
        && v.shapes.iter().any(|s| s.gain_shape && decision(s) == Some(Decision::Flat) && can_look(s));
    let more = pending.iter().any(|s| can_look(s)) || unsettled.iter().any(|s| can_look(s)) || seeking;
    let (mut outcome, mut reasons) = if !void.is_empty() {
        (Outcome::Void, void)
    } else if !regressions.is_empty() {
        let r = v.shapes.iter().filter(|s| regressions.contains(&s.id)).map(|s| {
            let l = s.decision.expect("a regression is a look");
            format!(
                "{}: regression ({} ±{:.2} % at {} pairs, margin {:.2} %)",
                s.id,
                pct(l.mean),
                l.half_width * 100.0,
                l.pairs,
                s.margin * 100.0
            )
        });
        (Outcome::Fail, r.collect())
    } else if more {
        let mut r: Vec<String> = pending
            .iter()
            .map(|s| match s.decision {
                None => format!("{}: {} pairs, the first look comes at {}", s.id, s.d.len(), cfg.min_pairs),
                Some(l) => {
                    format!(
                        "{}: undecided after {} pairs ({} ±{:.2} %)",
                        s.id,
                        l.pairs,
                        pct(l.mean),
                        l.half_width * 100.0
                    )
                }
            })
            .collect();
        r.extend(unsettled.iter().map(|s| {
            format!(
                "{}: tokens per step undecided after {} pairs{}: class identical decides on step time, so a PASS \
                 needs them flat",
                s.id,
                acceptance_pairs(s),
                acceptance_note(s)
            )
        }));
        if seeking {
            r.push(format!("no gain yet on {}: gain shapes look past flat", cfg.gain_shapes.join(", ")));
        }
        (Outcome::More, r)
    } else if !pending.is_empty() || !unsettled.is_empty() {
        let mut r = Vec::new();
        if !pending.is_empty() {
            let mut short = Vec::new();
            let mut long = Vec::new();
            for s in &pending {
                if s.d.len() < cfg.min_pairs {
                    short.push(format!(
                        "{}: {} pairs measured, {} dropped, still short of the first look of {}: re-measure the voided \
                         blocks",
                        s.id,
                        n,
                        n.saturating_sub(s.d.len()),
                        cfg.min_pairs
                    ));
                } else {
                    long.push(s.id.as_str());
                }
            }
            r.extend(short);
            if !long.is_empty() {
                r.push(format!(
                    "{}: still undecided at the cap of {} pairs: the owner's call",
                    long.join(", "),
                    cfg.max_pairs
                ));
            }
        }
        r.extend(unsettled.iter().map(|s| {
            format!(
                "{}: tokens per step still undecided at the cap of {} pairs{}: under class identical a PASS needs \
                 them flat; the owner's call",
                s.id,
                cfg.max_pairs,
                acceptance_note(s)
            )
        }));
        (Outcome::Fail, r)
    } else if !cfg.gain_shapes.is_empty() && !gained {
        (
            Outcome::Fail,
            vec![format!(
                "no gain on any gain shape ({}) by the cap of {} pairs",
                cfg.gain_shapes.join(", "),
                cfg.max_pairs
            )],
        )
    } else if !blockers.is_empty() {
        (Outcome::Fail, blockers.clone())
    } else {
        (Outcome::Pass, Vec::new())
    };
    // A PASS must also survive the shadow read that keeps the void cells' summaries: a dropped pair can only ever
    // refuse a PASS, never add one.
    if outcome == Outcome::Pass {
        // The shadow's same-arm controls come first: a drift the dropped blocks hide is a VOID, as the reported
        // controls' drift would be. The shadow look then refuses a PASS the dropped numbers contradict.
        let drift = shadow_control_drift(v, cfg, a, shadows)?;
        let shadow = shadow_blockers(v, cfg, shadows);
        if !drift.is_empty() {
            outcome = Outcome::Void;
            reasons = drift;
        } else if !shadow.is_empty() {
            outcome = Outcome::Fail;
            reasons = shadow;
        }
    }
    if outcome != Outcome::Fail || reasons != blockers {
        v.warnings.extend(blockers.iter().map(|b| format!("refuses a PASS: {b}")));
    }
    v.outcome = outcome;
    v.reasons = reasons;
    if matches!(v.outcome, Outcome::Pass | Outcome::Fail) {
        controls(v, cfg, a)?;
    }
    if v.outcome == Outcome::More {
        let order = pair_order(&v.seed, n);
        let (first, second) = match order {
            ArmOrder::BaseFirst => (&v.base, &v.candidate),
            ArmOrder::CandidateFirst => (&v.candidate, &v.base),
        };
        let arms = [first, second].into_iter().filter(|arm| arm.blocks <= n).map(|arm| arm.label.clone()).collect();
        // How many further pairs the undecided shapes need: the hard first look for a shape still short of it, the
        // variance estimate otherwise. A shape no look within the cap would decide makes the single estimate None:
        // a number for another shape must not hide it (its per-shape `pairs_to_decide` stays).
        let mut estimate: Option<usize> = None;
        let mut undecidable = false;
        for s in &v.shapes {
            if s.d.len() >= cfg.max_pairs {
                continue;
            }
            match s.decision.map(|l| l.decision) {
                None => {
                    let need = cfg.min_pairs.saturating_sub(s.d.len());
                    estimate = Some(estimate.map_or(need, |e| e.max(need)));
                }
                Some(Decision::Undecided) => match s.pairs_to_decide {
                    Some(total) => {
                        let need = total.saturating_sub(s.d.len());
                        estimate = Some(estimate.map_or(need, |e| e.max(need)));
                    }
                    None => undecidable = true,
                },
                _ => {}
            }
        }
        let pairs_estimate = (!undecidable).then_some(estimate).flatten();
        v.next = Some(Next { block: n, arms, pairs_estimate });
    }
    notes(v, cfg, a);
    Ok(())
}

/// Why a PASS would hide a slowdown the deciding statistic cannot see: stalls the candidate has beyond the base's
/// (counted beyond chance, or costing more time than the margin), stalls and a stall-free loss that add up past the
/// margin, later pairs whose mean fell past the margin after the decision froze, frames flags only the candidate
/// shows (outside the guard), and under class identical or the guard a credible loss of tokens per step; under the
/// guard, a credible loss of decode rate.
pub(super) fn pass_blockers(
    s: &ShapeVerdict,
    pairs: usize,
    guard: bool,
    class: ChangeClass,
    metric: Option<MetricOverride>,
    auto_step: bool,
) -> Vec<String> {
    let mut out = Vec::new();
    let clocks = s.max_clocks.max(1);
    // One engine stall is one stall per step clock (1 for batched engines, up to concurrency for separate clocks).
    if count_excess(s.stalls.candidate as f64, s.stalls.base as f64, f64::from(clocks)) {
        out.push(format!(
            "{}: the candidate stalled {} times against the base's {} over {pairs} pairs, beyond chance (one engine \
             stall counts once per step clock, at most {clocks} times)",
            s.id, s.stalls.candidate, s.stalls.base
        ));
    }
    let extra = s.stall_cost.candidate - s.stall_cost.base;
    if extra > s.margin {
        out.push(format!(
            "{}: stalls cost the candidate {:.2} % of its decode time against the base's {:.2} %, more than the {:.2} % \
             margin",
            s.id,
            s.stall_cost.candidate * 100.0,
            s.stall_cost.base * 100.0,
            s.margin * 100.0
        ));
    }
    // Decode rate already counts stalls; a stall-free step time decided flat or a gain needs them added back (while
    // undecided, its own mean past the margin says the same).
    let settled = matches!(s.decision.map(|l| l.decision), Some(Decision::Flat | Decision::Gain));
    if let Some(w) =
        s.step_with_stalls.filter(|w| settled && s.statistic == Statistic::StepMsExStalls && *w < -s.margin)
    {
        out.push(format!(
            "{}: with stalls counted, steps ran {} over all pairs, past the {:.2} % margin (stall-free {}): what the \
             stall rules and the stall-free decision each allow adds up past it",
            s.id,
            pct(w),
            s.margin * 100.0,
            s.step.map_or_else(|| "—".to_string(), pct)
        ));
    }
    if let (Some(f), Some(all)) = (s.decision, s.all_pairs)
        && matches!(f.decision, Decision::Flat | Decision::Gain)
        && all.decision != Decision::Regression
        && all.mean < -s.margin
    {
        out.push(format!(
            "{}: {} froze at {} pairs, but all {} pairs average {}, past the {:.2} % margin: later blocks ran slower",
            s.id,
            f.decision,
            f.pairs,
            all.pairs,
            pct(all.mean),
            s.margin * 100.0
        ));
    }
    if !guard {
        out.extend(candidate_only_flags(s));
    }
    // Under class kernel or explicit `--metric step-ms` / `engine-step-ms` (NOT automatic `auto_step`), tokens per
    // step is reported and never blocks a step-time decision.
    let explicit_step_override = !auto_step && metric.is_some_and(MetricOverride::is_step_time);
    if class != ChangeClass::Kernel && !explicit_step_override {
        match s.acceptance.filter(|l| l.decision == Decision::Regression) {
            Some(acc) if guard => out.push(format!(
                "{}: tokens per step fell {} ±{:.2} %, past the {:.2} % margin: step time, which decides, cannot see \
                 an acceptance loss",
                s.id,
                pct(acc.mean),
                acc.half_width * 100.0,
                s.margin * 100.0
            )),
            Some(acc) => out.push(format!(
                "{}: tokens per step fell {} under class identical, which decides on step time alone",
                s.id,
                pct(acc.mean)
            )),
            None => {}
        }
    }
    // Automatic step time decides on the step, but a decode or acceptance loss whose whole interval sits past the
    // guard margin still refuses a PASS. The shape's own margin is tighter than that guard, so the look's decision
    // is not what flags it.
    if auto_step && s.statistic == Statistic::StepMsExStalls {
        if let Some(l) = s.acceptance.filter(|l| l.mean + l.half_width < -GUARD_MARGIN) {
            out.push(format!(
                "{}: tokens per step fell {} ±{:.2} %, past the {:.2} % guard margin",
                s.id,
                pct(l.mean),
                l.half_width * 100.0,
                GUARD_MARGIN * 100.0
            ));
        }
        if let Some(l) = s.decode_rate.filter(|l| l.mean + l.half_width < -GUARD_MARGIN) {
            out.push(format!(
                "{}: decode tok/s fell {} ±{:.2} %, past the {:.2} % guard margin",
                s.id,
                pct(l.mean),
                l.half_width * 100.0,
                GUARD_MARGIN * 100.0
            ));
        }
    } else if let Some(l) = s.decode_rate.filter(|l| l.decision == Decision::Regression) {
        out.push(format!(
            "{}: decode rate (tokens per step over step time) fell {} ±{:.2} % over all pairs, past the {:.2} % \
             margin",
            s.id,
            pct(l.mean),
            l.half_width * 100.0,
            s.margin * 100.0
        ));
    }
    out
}

/// Why a PASS must be withheld when the pairs dropped as void are read too: the shadow look over every paired block,
/// its decision, its blockers (stalls, flags, acceptance, decode rate) and an unsettled tokens-per-step look must also
/// be PASS. Only shapes with dropped pairs are checked, so a verdict without voids is unchanged; the shadow can only
/// refuse, never add, a PASS.
pub(super) fn shadow_blockers(v: &Verdict, cfg: &VerdictConfig, shadows: &[ShapeVerdict]) -> Vec<String> {
    let mut out = Vec::new();
    for (s, live) in shadows.iter().zip(&v.shapes) {
        let dropped = s.d.len().saturating_sub(live.d.len());
        if dropped == 0 {
            continue;
        }
        let decision = s.decision.map(|l| l.decision);
        let mut why = Vec::new();
        match s.decision {
            Some(l) if l.decision == Decision::Regression => why.push(format!(
                "regression ({} ±{:.2} % at {} pairs, margin {:.2} %)",
                pct(l.mean),
                l.half_width * 100.0,
                l.pairs,
                s.margin * 100.0
            )),
            None => why.push(format!("still short of the first look at {} pairs", cfg.min_pairs)),
            Some(l) if l.decision == Decision::Undecided => {
                why.push(format!("undecided after {} pairs ({} ±{:.2} %)", l.pairs, pct(l.mean), l.half_width * 100.0))
            }
            _ => {}
        }
        let prefix = format!("{}: ", s.id);
        for b in pass_blockers(s, s.d.len(), cfg.guard, v.class, v.metric, v.auto_step) {
            why.push(b.strip_prefix(&prefix).unwrap_or(&b).to_string());
        }
        if let (Some(f), Some(all)) = (s.decision, s.all_pairs)
            && matches!(f.decision, Decision::Flat | Decision::Gain)
            && all.decision == Decision::Regression
        {
            why.push(format!(
                "{} frozen at {} pairs, but all {} pairs say regression ({} ±{:.2} %)",
                f.decision,
                f.pairs,
                all.pairs,
                pct(all.mean),
                all.half_width * 100.0
            ));
        }
        if v.class == ChangeClass::Identical
            && !cfg.guard
            && !v.auto_step
            && matches!(decision, Some(Decision::Flat | Decision::Gain))
            && s.acceptance.is_none_or(|l| l.decision == Decision::Undecided)
        {
            why.push(format!(
                "tokens per step undecided after {} pairs{}: a PASS needs them flat",
                s.acceptance.map_or(s.d.len(), |l| l.pairs),
                s.acceptance.map_or_else(String::new, |l| format!(" ({} ±{:.2} %)", pct(l.mean), l.half_width * 100.0))
            ));
        }
        if !why.is_empty() {
            out.push(format!("{}: with {dropped} pair(s) dropped as void counted, {}", s.id, why.join("; ")));
        }
    }
    // A gain comparison needs its gain in the shadow too: the dropped pairs must not be the only place it appears.
    if !v.gain_shapes.is_empty()
        && !shadows.iter().any(|s| s.gain_shape && s.decision.map(|l| l.decision) == Some(Decision::Gain))
    {
        out.push(format!(
            "with the dropped pairs counted, no gain on any gain shape ({}) by the {} pairs measured: a PASS needs one",
            v.gain_shapes.join(", "),
            v.pairs
        ));
    }
    out
}

/// Symmetric two-sided A/A drift check: `rule` already carries the per-tail level `α′ / (2 × total_tests)`, so
/// either direction (`mean - h > 0` or `mean + h < 0`) flags drift equally (never hiding a thermal slowdown behind
/// a wide guard margin), an interval straddling 0 inside `±margin` is flat, and a wider interval is undecided.
pub(super) fn aa_control_look(rule: &Rule, d: &[f64]) -> Option<LookRecord> {
    let mut look = LookRecord::from(rule.look(d)?);
    look.decision = if look.mean - look.half_width > 0.0 {
        Decision::Gain
    } else if look.mean + look.half_width < 0.0 {
        Decision::Regression
    } else if look.mean.abs() + look.half_width < rule.margin() {
        Decision::Flat
    } else {
        Decision::Undecided
    };
    Some(look)
}

/// The same-arm controls over every block of each arm, void cells and unpaired blocks included: a PASS must also be
/// free of drift the reported (non-void) controls cannot see. Only shapes with a void block are checked; with no voids
/// the live controls read the same blocks.
pub(super) fn shadow_control_drift(
    v: &Verdict,
    cfg: &VerdictConfig,
    a: &Arms,
    shadows: &[ShapeVerdict],
) -> Result<Vec<String>, String> {
    let mut drift = Vec::new();
    let arms = [(v.base.label.clone(), &a.base), (v.candidate.label.clone(), &a.cand)];
    let tests_for: Vec<usize> =
        shadows.iter().map(|_| arms.iter().filter(|(_, blocks)| blocks.len() / 2 >= cfg.min_pairs).count()).collect();
    let rules = shadows
        .iter()
        .zip(&tests_for)
        .map(|(s, tests)| {
            shape_rule(cfg, &s.id, v.inboot, false)?
                .shared_among(shadows.len().saturating_mul(*tests).saturating_mul(2))
        })
        .collect::<Result<Vec<_>, _>>()?;
    for (label, blocks) in &arms {
        for (s, rule) in shadows.iter().zip(&rules) {
            // Every block counts here, void or unpaired; the reported control already reads the no-void case.
            let voids = a.base.iter().chain(&a.cand).filter(|b| void_reason(b, &s.id).is_some()).count();
            if voids == 0 {
                continue;
            }
            let mut sorted: Vec<&Block> = blocks.to_vec();
            sorted.sort_by(|x, y| x.started_unix_s.total_cmp(&y.started_unix_s));
            let half = sorted.len() / 2;
            if half < cfg.min_pairs {
                continue;
            }
            let (early, late) = (&sorted[..half], &sorted[sorted.len() - half..]);
            let Some(look) = early
                .iter()
                .zip(late)
                .take(rule.max_pairs())
                .map(|(x, y)| {
                    let bx = s.statistic.of_block(x, &s.id).ok()?;
                    let by = s.statistic.of_block(y, &s.id).ok()?;
                    speed_log_ratio(bx, by, s.statistic.faster())
                })
                .collect::<Option<Vec<f64>>>()
                .and_then(|d| aa_control_look(rule, &d))
            else {
                continue;
            };
            if matches!(look.decision, Decision::Gain | Decision::Regression) {
                drift.push(format!(
                    "{label} A/A with {voids} void block(s) counted, {}: its later {half} blocks ran {} against its \
                     earlier {half} ({} ±{:.2} %): drift or contamination within the arm",
                    s.id,
                    pct(look.mean),
                    look.decision,
                    look.half_width * 100.0
                ));
            }
        }
    }
    Ok(drift)
}

/// A frames flag the candidate carries and the base does not (other than one read as chance).
pub(super) fn candidate_only_flags(s: &ShapeVerdict) -> Option<String> {
    let new: Vec<&str> = s
        .flags
        .candidate
        .iter()
        .filter(|f| !s.flags.base.contains(f) && !s.chance_flags.contains(f))
        .map(String::as_str)
        .collect();
    (!new.is_empty()).then(|| format!("{}: the candidate's frames carry {}, the base's do not", s.id, new.join(", ")))
}

/// Same boot: the randomized order is what cancels drift between the arms, so a pair measured in the other order than
/// the seed's leaves that drift in d. Across boots the arms cannot alternate.
pub(super) fn order_blockers(v: &Verdict, a: &Arms) -> Vec<String> {
    if v.design != Design::SameBoot {
        return Vec::new();
    }
    let off: Vec<String> = (0..v.pairs)
        .filter(|&k| {
            let base_first = a.base[k].started_unix_s <= a.cand[k].started_unix_s;
            base_first != (pair_order(&v.seed, k) == ArmOrder::BaseFirst)
        })
        .map(|k| k.to_string())
        .collect();
    if off.is_empty() {
        return Vec::new();
    }
    vec![format!(
        "pairs {} ran in the other order than the seed's: the randomized order is what cancels drift between the arms \
         in one boot (verdict prints each next order)",
        off.join(", ")
    )]
}

/// The same rule on each arm's earlier half against its later half (by start time; the middle block of an odd count
/// is left out), on every block the arm has. Its per-look level is shared among the controls run (shapes × arms), so
/// together they VOID an unchanged comparison about α′ of the time, not α′ per control.
pub(super) fn controls(v: &mut Verdict, cfg: &VerdictConfig, a: &Arms) -> Result<(), String> {
    let mut drift = Vec::new();
    let mut undecided = Vec::new();
    let arms = [(v.base.label.clone(), &a.base), (v.candidate.label.clone(), &a.cand)];
    // Per shape and arm, a void cell is not evidence: the halves read the remaining blocks. The per-look level is
    // shared among the controls that run for that shape.
    let tests_for: Vec<usize> = v
        .shapes
        .iter()
        .map(|s| {
            arms.iter()
                .filter(|(_, blocks)| {
                    blocks.iter().filter(|b| void_reason(b, &s.id).is_none()).count() / 2 >= cfg.min_pairs
                })
                .count()
        })
        .collect();
    let total_tests: usize = tests_for.iter().sum();
    let rules = v
        .shapes
        .iter()
        .map(|s| shape_rule(cfg, &s.id, v.inboot, false)?.shared_among(total_tests.saturating_mul(2)))
        .collect::<Result<Vec<_>, _>>()?;
    for (label, blocks) in &arms {
        for (s, rule) in v.shapes.iter().zip(&rules) {
            let mut sorted: Vec<&Block> = blocks.iter().copied().filter(|b| void_reason(b, &s.id).is_none()).collect();
            sorted.sort_by(|x, y| x.started_unix_s.total_cmp(&y.started_unix_s));
            let half = sorted.len() / 2;
            if half < cfg.min_pairs {
                continue;
            }
            let (early, late) = (&sorted[..half], &sorted[sorted.len() - half..]);
            let d = early
                .iter()
                .zip(late)
                .take(rule.max_pairs())
                .map(|(x, y)| {
                    let bx = s.statistic.of_block(x, &s.id)?;
                    let by = s.statistic.of_block(y, &s.id)?;
                    speed_log_ratio(bx, by, s.statistic.faster()).ok_or_else(|| {
                        format!("{label} blocks, shape {}: a non-positive value cannot be compared", s.id)
                    })
                })
                .collect::<Result<Vec<f64>, _>>()?;
            let Some(look) = aa_control_look(rule, &d) else { continue };
            match look.decision {
                Decision::Gain | Decision::Regression => drift.push(format!(
                    "{label} A/A, {}: its later {half} blocks ran {} against its earlier {half} ({}, ±{:.2} %): drift \
                     or contamination within the arm",
                    s.id,
                    pct(look.mean),
                    look.decision,
                    look.half_width * 100.0
                )),
                Decision::Undecided => undecided.push(format!("{label} {}", s.id)),
                Decision::Flat => {}
            }
            v.controls.push(Control { arm: label.clone(), shape: s.id.clone(), blocks: 2 * half, look });
        }
    }
    if !undecided.is_empty() {
        v.notes.push(format!(
            "A/A undecided on {}: its halves neither show drift nor rule it out at the controls' level; accepted, not \
             confirmed",
            undecided.join(", ")
        ));
    }
    if !drift.is_empty() {
        let was = v.outcome.as_str();
        v.outcome = Outcome::Void;
        let mut reasons = drift;
        if v.reasons.is_empty() {
            reasons.push(format!("otherwise {was}"));
        }
        reasons.extend(v.reasons.drain(..).map(|r| format!("otherwise {was}: {r}")));
        v.reasons = reasons;
    }
    // Non-void blocks are what a control can read: a void-reduced arm is short even when its block count is not.
    let mut uncontrolled: Vec<String> = Vec::new();
    for (label, blocks) in &arms {
        let short: Vec<(String, usize)> = v
            .shapes
            .iter()
            .filter_map(|s| {
                let live = blocks.iter().filter(|b| void_reason(b, &s.id).is_none()).count();
                (live / 2 < cfg.min_pairs).then(|| (s.id.clone(), live))
            })
            .collect();
        if !short.is_empty() {
            let min = short.iter().map(|(_, n)| *n).min().unwrap_or(0);
            let ids = short.iter().map(|(id, _)| id.as_str()).collect::<Vec<_>>().join(", ");
            uncontrolled.push(format!("{label} {min} non-void blocks ({ids})"));
        }
    }
    if v.outcome == Outcome::Pass && !uncontrolled.is_empty() {
        v.warnings.push(format!(
            "no same-arm control: {} against the {} non-void blocks per arm a shape's A/A needs, so nothing checks this \
             PASS for drift within an arm",
            uncontrolled.join(", "),
            2 * cfg.min_pairs
        ));
    }
    Ok(())
}

/// What to read beside the outcome: blocks awaiting a partner, ignored pairs, shapes whose cache service is unverified,
/// paired blocks far apart across boots, shapes a one-boot design can never call flat, and statistics a later flag
/// switched.
pub(super) fn notes(v: &mut Verdict, cfg: &VerdictConfig, a: &Arms) {
    let n = v.pairs;
    for (label, blocks) in [(&v.base.label, a.base.len()), (&v.candidate.label, a.cand.len())] {
        if blocks > n {
            let which = if blocks == n + 1 {
                format!("block {n} awaits")
            } else {
                format!("blocks {n} to {} await", blocks - 1)
            };
            v.warnings.push(format!("{label} {which} a partner: unpaired blocks enter only the same-arm control"));
        }
    }
    // Voids shorten a shape's live looks; only a shape with more live pairs than the cap loses them to it.
    if v.shapes.iter().any(|s| s.d.len() > cfg.max_pairs) {
        v.warnings.push(format!("pairs past max_pairs ({}) are ignored by the rule", cfg.max_pairs));
    }
    if v.design == Design::OneBootPerArm {
        v.warnings.extend(cfg.never_flat());
    }
    // A request whose usage carries no cached tokens may have missed its prefix unseen, and a cache-off cell's timed
    // passes include prefill: said, never refused (`decide` refuses only a cache-off cell paired with a cached one).
    for s in &v.shapes {
        let at = |pick: fn(&PrefixCheck) -> bool| -> String {
            let arms = [(&v.base.label, &a.base), (&v.candidate.label, &a.cand)].into_iter();
            let per_arm: Vec<String> = arms
                .filter_map(|(label, blocks)| {
                    let ks: Vec<String> = blocks
                        .iter()
                        .filter(|b| b.shape(&s.id).and_then(|m| m.prefix.as_ref()).is_some_and(pick))
                        .map(|b| b.block.to_string())
                        .collect();
                    (!ks.is_empty()).then(|| format!("{label} block(s) {}", ks.join(", ")))
                })
                .collect();
            per_arm.join(" and ")
        };
        let unverified = at(|p| p.unreported > 0);
        if !unverified.is_empty() {
            v.warnings.push(format!(
                "{}: cache service unverified: timed requests of {unverified} reported no cached tokens, so a prefix \
                 miss there could not be seen",
                s.id
            ));
        }
        let off = at(|p| p.cache_off);
        if !off.is_empty() {
            v.warnings.push(format!(
                "{}: prefix cache off or every prompt evicted: timed passes include prefill ({off})",
                s.id
            ));
        }
    }
    if let Some(gap) = v.arm_gap_s.filter(|g| *g > ARM_GAP_WARN_S) {
        // A driver every block reports was compared, so it is no longer drift.
        let driver = if a.base.iter().chain(&a.cand).all(|b| drivers(b).is_some()) { "" } else { "driver, " };
        v.warnings.push(format!(
            "the arms' paired blocks ran up to {} apart: calendar drift ({driver}firmware, thermals, other load) that \
             the boot floor's calibration may not cover can pass for the change; measure the base arm on the \
             candidate's day",
            duration(gap)
        ));
    }
    for s in &v.shapes {
        if let (false, Some(share)) = (s.chance_flags.is_empty(), s.skipped_share.as_ref()) {
            v.notes.push(format!(
                "{}: {} within chance: double gaps {:.2} % of the {}'s one-stream steps against {:.2} % of the {}'s, \
                 averaged over {} block pairs, not credibly more in the flagged arm; step time kept, no PASS refused",
                s.id,
                s.chance_flags.join(", "),
                share.candidate * 100.0,
                v.candidate.label,
                share.base * 100.0,
                v.base.label,
                n
            ));
        }
        if let Some(sw) = &s.switched {
            v.notes.push(format!(
                "{}: decided on decode rate since {} block {}, whose frames carry {}: every look, the earlier pairs' \
                 included, is now read on decode rate instead of step time",
                s.id,
                sw.arm,
                sw.block,
                sw.flags.join(", ")
            ));
        }
        if v.class == ChangeClass::Identical
            && let Some(acc) = s.acceptance.filter(|l| cfg.guard && l.decision == Decision::Undecided)
        {
            v.notes.push(format!(
                "{}: tokens per step undecided ({} ±{:.2} %): acceptance unresolved at this noise; the guard refuses a \
                 PASS only on a credible loss past its {:.2} % margin",
                s.id,
                pct(acc.mean),
                acc.half_width * 100.0,
                s.margin * 100.0
            ));
        }
    }
}
