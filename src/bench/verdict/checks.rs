use super::*;

/// The thresholds a comparison was judged against, as a reason quotes them.
pub(super) fn thresholds_label(t: &crate::kl::Thresholds) -> String {
    let mut parts = Vec::new();
    if let Some(m) = t.max_kl {
        parts.push(format!("mean KL <= {m} nats"));
    }
    if let Some(m) = t.min_top1 {
        parts.push(format!("top-1 >= {:.2} %", m * 100.0));
    }
    if let Some(m) = t.max_tv {
        parts.push(format!("mean TV <= {:.2} %", m * 100.0));
    }
    if let Some(m) = t.max_cvar1_tv {
        parts.push(format!("CVaR 1 % TV <= {:.2} %", m * 100.0));
    }
    parts.join(", ")
}

/// The fidelity line beside the outcome: judged or not, the metrics and the report's candidate image, and lab-only
/// when the report is raw tier.
pub(super) fn fidelity_line(f: &Fidelity) -> String {
    let judged = if !f.thresholds.is_judged() {
        "measured, not judged".to_string()
    } else {
        format!("thresholds {}", thresholds_label(&f.thresholds))
    };
    let image = f.candidate_image_digest.as_deref().unwrap_or("no image digest");
    let raw = if crate::session::is_raw(f.text_tier) { "; raw tier, lab-only" } else { "" };
    format!(
        "{judged}; mean KL {:.4} nats, top-1 {:.2} %; candidate image {image}{raw}",
        f.mean_kl,
        f.top1_agreement * 100.0
    )
}

/// Why a kernel PASS is withheld for its KL evidence, or None when the report is judged (by its metrics and
/// thresholds, not its status label), passing, and every paired candidate block names its scored image.
pub(super) fn fidelity_blocker(ev: Option<&FidelityEvidence>, paired_candidate: &[Option<String>]) -> Option<String> {
    let Some(ev) = ev else {
        return Some(
            "class kernel needs a judged KL report bound to the candidate's image: pass verdict --kl-report PATH \
             (kl compare/kl score --json-out)"
                .into(),
        );
    };
    let c = &ev.comparison;
    let judged = c.thresholds.is_judged();
    if !judged {
        return Some(format!(
            "the KL report {} was measured without thresholds: judge it (kl compare --max-kl / --min-top1 / --max-tv / \
             --max-cvar1-tv) before a kernel PASS",
            ev.path
        ));
    }
    if let Err(e) = c.thresholds.validate() {
        return Some(format!(
            "the KL report {} declares invalid thresholds ({}): a kernel PASS needs judged, valid limits",
            ev.path, e
        ));
    }
    if !c.mean_kl.is_finite()
        || c.mean_kl < 0.0
        || !c.top1_agreement.is_finite()
        || !(0.0..=1.0).contains(&c.top1_agreement)
    {
        return Some(format!(
            "the KL report {} carries metrics outside their ranges (mean KL {}, top-1 {}): not evidence for a PASS",
            ev.path, c.mean_kl, c.top1_agreement
        ));
    }
    // `kl compare` WARNs on these; a hand-edited PASS label must not turn incomplete coverage into evidence.
    if c.positions == 0 || c.uncovered > 0 {
        return Some(format!(
            "the KL report {} covers {} positions with {} uncovered: judged evidence needs at least one compared \
             position and none uncovered",
            ev.path, c.positions, c.uncovered
        ));
    }
    // The evidence, recomputed from the numbers: a stale or edited status label cannot turn a breach into a PASS.
    let mut breaches = c.breaches.clone();
    let mut breach = |s: String| {
        if !breaches.contains(&s) {
            breaches.push(s);
        }
    };
    if let Some(m) = c.thresholds.max_kl.filter(|m| c.mean_kl > *m) {
        breach(format!("mean KL {:.4} nats above --max-kl {m}", c.mean_kl));
    }
    if let Some(m) = c.thresholds.min_top1.filter(|m| c.top1_agreement < *m) {
        breach(format!("top-1 agreement {:.2} % below --min-top1 {m}", c.top1_agreement * 100.0));
    }
    if let Some(m) = c.thresholds.max_tv {
        match c.mean_tv {
            Some(tv) if !tv.is_finite() || !(0.0..=1.0).contains(&tv) => {
                breach(format!("mean TV {tv} outside [0, 1] for --max-tv {:.2} %", m * 100.0))
            }
            Some(tv) if tv > m => {
                breach(format!("mean TV lower bound {:.2} % above --max-tv {:.2} %", tv * 100.0, m * 100.0))
            }
            Some(tv) => {
                let upper = c.mean_tv_upper.or_else(|| c.mean_tv_tail_bound.map(|tb| tv + tb));
                match upper {
                    Some(u) if u.is_finite() && u <= m => {}
                    Some(u) => breach(format!(
                        "mean TV upper bound {:.2} % above --max-tv {:.2} % (inconclusive top-k truncation)",
                        u * 100.0,
                        m * 100.0
                    )),
                    None => breach(format!("mean TV upper bound missing for --max-tv {:.2} %", m * 100.0)),
                }
            }
            None => breach(format!("mean TV missing for --max-tv {:.2} %", m * 100.0)),
        }
    }
    if let Some(m) = c.thresholds.max_cvar1_tv {
        match c.cvar1_tv {
            Some(c1) if !c1.is_finite() || !(0.0..=1.0).contains(&c1) => {
                breach(format!("CVaR 1 % TV {c1} outside [0, 1] for --max-cvar1-tv {:.2} %", m * 100.0))
            }
            Some(c1) if c1 > m => {
                breach(format!("CVaR 1 % TV lower bound {:.2} % above --max-cvar1-tv {:.2} %", c1 * 100.0, m * 100.0))
            }
            Some(_) => match c.cvar1_tv_upper {
                Some(u) if u.is_finite() && u <= m => {}
                Some(u) => breach(format!(
                    "CVaR 1 % TV upper bound {:.2} % above --max-cvar1-tv {:.2} % (inconclusive top-k truncation)",
                    u * 100.0,
                    m * 100.0
                )),
                None => breach(format!("CVaR 1 % TV upper bound missing for --max-cvar1-tv {:.2} %", m * 100.0)),
            },
            None => breach(format!("CVaR 1 % TV missing for --max-cvar1-tv {:.2} %", m * 100.0)),
        }
    }
    if c.status != Status::Pass || !breaches.is_empty() {
        let detail = if breaches.is_empty() { String::new() } else { format!(" ({})", breaches.join("; ")) };
        return Some(format!(
            "the KL report {} is {} under its thresholds ({}){detail}: mean KL {:.4} nats, top-1 {:.2} %",
            ev.path,
            c.status,
            thresholds_label(&c.thresholds),
            c.mean_kl,
            c.top1_agreement * 100.0
        ));
    }
    let Some(d) = c.candidate_image_digest.as_deref() else {
        return Some(format!(
            "the KL report {} names no candidate image digest: it cannot be bound to the candidate arm",
            ev.path
        ));
    };
    if paired_candidate.is_empty() {
        return Some(format!(
            "the KL report {} names candidate image {d}, but the arms have no paired candidate block to bind it to",
            ev.path
        ));
    }
    let missing = paired_candidate.iter().filter(|x| x.is_none()).count();
    if missing > 0 {
        return Some(format!(
            "the KL report {} scored image {d}, but {missing} of {} paired candidate blocks name no image digest \
             (measure --image-digest): the report cannot be bound to all that was measured",
            ev.path,
            paired_candidate.len()
        ));
    }
    if let Some(other) = paired_candidate.iter().flatten().find(|x| x.as_str() != d) {
        return Some(format!(
            "the KL report {} scored image {d}, but a paired candidate block ran {other}: a report of another image \
             is not this change's fidelity",
            ev.path
        ));
    }
    None
}

pub(super) fn blocks<'a>(a: &[&'a Input]) -> Vec<&'a Block> {
    a.iter().map(|i| &i.block).collect()
}

pub(super) struct Arms<'a> {
    /// Every block of each arm in index order; the first `pairs` of each are paired.
    pub(super) base: Vec<&'a Block>,
    pub(super) cand: Vec<&'a Block>,
    pub(super) pairs: usize,
}

pub(super) fn candidate_label(inputs: &[Input], base: &str, want: Option<&str>) -> Result<String, String> {
    let labels: BTreeSet<&str> = inputs.iter().map(|i| i.block.arm.as_str()).collect();
    match labels.iter().find(|l| **l != base) {
        Some(c) if labels.len() == 2 && labels.contains(base) && want.is_none_or(|w| w == *c) => Ok(c.to_string()),
        _ => Err(format!(
            "verdict compares two arms, a base labelled {base:?} (--base) and {}; the blocks carry {}",
            want.map_or_else(|| "one candidate".to_string(), |w| format!("a candidate labelled {w:?} (--candidate)")),
            labels.iter().map(|l| format!("{l:?}")).collect::<Vec<_>>().join(", ")
        )),
    }
}

/// The same measurement under two names (a file given twice, or a copy relabelled as the other arm) would pair a block
/// with itself: zero spread, an instant decision. The fingerprint is the measured statistics, never their timestamps:
/// a copy retimed to dodge `no_overlap` still holds the same numbers.
pub(super) fn no_block_twice(inputs: &[Input]) -> Result<(), String> {
    let mut seen: BTreeMap<String, &str> = BTreeMap::new();
    for i in inputs {
        let b = &i.block;
        let mut measured = json!({
            "seed": b.seed,
            "skip_steps": b.skip_steps,
            "shapes": b.shapes.iter().map(|m| json!({
                "shape": &m.shape,
                "prompts": &m.prompts_sha256,
                "summary": &m.summary,
                "unmeasured": &m.unmeasured,
                "passes": m.passes.iter().map(|p| json!({"index": p.index, "stats": &p.stats}))
                    .collect::<Vec<_>>(),
            })).collect::<Vec<_>>(),
        });
        // In-boot prefix reuse sends the same prompts again under the next block index. The index is what pairs the
        // arms, so two reused-prefix blocks are not one measurement copied under two names.
        if b.inboot {
            measured["block"] = json!(b.block);
        }
        let print = sha256_json(&measured);
        if let Some(prev) = seen.insert(print, &i.name) {
            return Err(format!("{prev} and {} hold the same measurement: a block counts once, in one arm", i.name));
        }
    }
    Ok(())
}

/// One server runs one block at a time: blocks whose measurement times overlap ran on different servers (or their
/// clocks disagree), and neither design covers that.
pub(super) fn no_overlap(inputs: &[Input]) -> Result<(), String> {
    let mut by_start: Vec<&Input> = inputs.iter().collect();
    by_start.sort_by(|x, y| x.block.started_unix_s.total_cmp(&y.block.started_unix_s));
    let mut latest: Option<&Input> = None;
    for i in by_start {
        if let Some(p) = latest.filter(|p| p.block.ended_unix_s > i.block.started_unix_s) {
            return Err(format!(
                "{} started {:.1} s before {} ended: two blocks cannot have run at once on one server, so they ran on \
                 different servers (or with different clocks), which no design compares",
                i.name,
                p.block.ended_unix_s - i.block.started_unix_s,
                p.name
            ));
        }
        if latest.is_none_or(|p| i.block.ended_unix_s > p.block.ended_unix_s) {
            latest = Some(i);
        }
    }
    Ok(())
}

/// One arm's blocks in index order, numbered from 0 without gaps or repeats.
pub(super) fn arm<'a>(inputs: &'a [Input], label: &str) -> Result<Vec<&'a Input>, String> {
    let mut by: BTreeMap<u32, &Input> = BTreeMap::new();
    for i in inputs.iter().filter(|i| i.block.arm == label) {
        if let Some(prev) = by.insert(i.block.block, i) {
            return Err(format!("{label} block {} is given twice ({} and {})", i.block.block, prev.name, i.name));
        }
    }
    if let Some((k, (index, i))) = by.iter().enumerate().find(|(k, (index, _))| **index as usize != *k) {
        return Err(format!(
            "{label} blocks must be numbered from 0 without gaps: block {k} is missing ({} is block {index})",
            i.name
        ));
    }
    Ok(by.into_values().collect())
}

/// Everything two blocks must share: the seed, class, shapes, window, rule, request extras (between arms only with
/// `allow_request_diff`), every shape measured on the step clock with decode and tokens per step counted the same way,
/// and GPU state that is known, equal in power limits and unthrottled. Returns what a waiver left unchecked.
pub(super) fn comparable(inputs: &[Input], opts: &Options) -> Result<Vec<String>, String> {
    let differ = |what: &str, r: &Input, a: &dyn std::fmt::Debug, i: &Input, b: &dyn std::fmt::Debug| {
        format!("{what} differs: {a:?} in {}, {b:?} in {}", r.name, i.name)
    };
    let first = &inputs[0];
    let f = &first.block;
    // Anchored to the first block that carries each field, never to inputs[0]: a field-less first block (a block of
    // the shape written before the field existed) must not hide two later, different runs or builds.
    let run_ref = inputs.iter().find(|i| i.block.run.is_some());
    let build_ref = inputs.iter().find(|i| i.tool_build.is_some());
    let known = |x: &Block| !x.key.power_limits_w.is_empty() && x.key.power_limits_w.iter().all(Option::is_some);
    let powered = inputs.iter().find(|i| known(&i.block));
    for i in inputs {
        let b = &i.block;
        // Two runs' blocks were measured against different directories' blocks, so nothing pairs them.
        if let Some(r) = run_ref
            && let (Some(a), Some(other)) = (&r.block.run, &b.run)
            && a != other
        {
            return Err(format!(
                "the run differs: {a:?} in {}, {other:?} in {} (blocks of two runs are not one comparison)",
                r.name, i.name
            ));
        }
        if let Some(r) = build_ref
            && let (Some(a), Some(other)) = (&r.tool_build, &i.tool_build)
            && a != other
        {
            return Err(differ("tool_build", r, a, i, other));
        }
        if b.seed != f.seed {
            return Err(differ("the seed", first, &f.seed, i, &b.seed));
        }
        if b.class != f.class {
            return Err(differ("the change class", first, &f.class.as_str(), i, &b.class.as_str()));
        }
        if b.key.shapes_sha256 != f.key.shapes_sha256 {
            let what = "the shape definitions (shapes_sha256)";
            return Err(differ(what, first, &f.key.shapes_sha256, i, &b.key.shapes_sha256));
        }
        if b.skip_steps != f.skip_steps {
            return Err(differ("skip_steps", first, &f.skip_steps, i, &b.skip_steps));
        }
        if b.key.verdict_sha256 != f.key.verdict_sha256 {
            let what = "the verdict rule (verdict_sha256)";
            return Err(differ(what, first, &f.key.verdict_sha256, i, &b.key.verdict_sha256));
        }
        // Within an arm the request extras never change; between arms only when the switch is a request field.
        let what = "the shared request extras (request_sha256)";
        let own = inputs.iter().find(|j| j.block.arm == b.arm).expect("the block itself");
        if b.key.request_sha256 != own.block.key.request_sha256 {
            return Err(differ(what, own, &own.block.key.request_sha256, i, &b.key.request_sha256) + " within one arm");
        }
        if b.key.request_sha256 != f.key.request_sha256 && !opts.allow_request_diff {
            let hint = " (pass --allow-request-diff when the arm switch is a request field)";
            return Err(differ(what, first, &f.key.request_sha256, i, &b.key.request_sha256) + hint);
        }
        let ids = |x: &Block| x.shapes.iter().map(|m| m.shape.id.clone()).collect::<Vec<_>>();
        if ids(b) != ids(f) {
            return Err(differ("the measured shapes", first, &ids(f), i, &ids(b)));
        }
        if let Some(m) = b.shapes.iter().find(|m| m.summary.is_none()) {
            return Err(format!(
                "{}: shape {} was not measured ({}): re-measure that block",
                i.name,
                m.shape.id,
                m.unmeasured.as_deref().unwrap_or("no reason recorded")
            ));
        }
        // Older blocks timed pooled frame gaps, which read a skipped frame as a slow step.
        let pre_clock =
            |m: &MeasuredShape| m.passes.iter().filter_map(|p| p.stats.as_ref()).any(|s| s.stream_steps == 0);
        if let Some(m) = b.shapes.iter().find(|m| pre_clock(m)) {
            return Err(format!(
                "{}: shape {} was measured before the shared step clock (an older sonde-llm): re-measure that block",
                i.name, m.shape.id
            ));
        }
        let counted_alike = |what: &str, exact: fn(&ShapeSummary) -> bool, yes: &str, no: &str| {
            let exact = |m: &MeasuredShape| m.summary.as_ref().is_some_and(exact);
            match f.shapes.iter().zip(&b.shapes).find(|(x, y)| exact(x) != exact(y)) {
                Some((x, y)) => Err(format!(
                    "shape {}: {what} was counted {} in {} and {} in {} (usage on every frame missing in one): the \
                     values are not comparable",
                    x.shape.id,
                    if exact(x) { yes } else { no },
                    first.name,
                    if exact(y) { yes } else { no },
                    i.name
                )),
                None => Ok(()),
            }
        };
        counted_alike("decode", |s| s.decode_in_window, "inside the steady window", "over whole streams")?;
        counted_alike(
            "tokens per step",
            |s| s.tokens_per_step_exact,
            "exactly over the window",
            "over whole requests",
        )?;
        gpu_state(i, opts.waive_gpu_state)?;
        if let Some(p) = powered.filter(|p| known(b) && p.block.key.power_limits_w != b.key.power_limits_w) {
            let what = "the GPU power limits (W)";
            return Err(differ(what, p, &p.block.key.power_limits_w, i, &b.key.power_limits_w));
        }
    }
    // A build string unknown in any block, or a shared dirty/unknown one, proves less than a committed revision.
    let unknown: Vec<&str> = inputs.iter().filter(|i| i.tool_build.is_none()).map(|i| i.name.as_str()).collect();
    let builds: BTreeSet<&str> = inputs.iter().filter_map(|i| i.tool_build.as_deref()).collect();
    let mut build_warnings = Vec::new();
    if unknown.is_empty() && builds.len() == 1 {
        let build = *builds.first().expect("one build string");
        if crate::bench::measure::build_unproven(build) {
            build_warnings.push(format!(
                "tool build {build:?} is not a committed revision: equal strings across blocks prove no more than \
                 that"
            ));
        }
    }
    if !unknown.is_empty() {
        build_warnings.push(format!(
            "the tool build is unknown in {} (written before receipts recorded one): a build change could pass for \
             the arms' difference",
            unknown.join(", ")
        ));
    }
    // Under the waiver, limits known for some blocks and not others leave the arms' caps uncompared.
    let mut by_arm: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    for i in inputs {
        let e = by_arm.entry(i.block.arm.as_str()).or_default();
        e.0 += usize::from(known(&i.block));
        e.1 += 1;
    }
    let partial = by_arm.values().any(|&(k, _)| k > 0) && by_arm.values().any(|&(k, n)| k < n);
    let mut warnings = match powered.filter(|_| partial) {
        Some(p) => vec![format!(
            "power limits recorded in {} blocks ({:?} W): --waive-gpu-state leaves the rest unchecked, so the arms' \
             power caps may differ",
            by_arm.iter().map(|(arm, (k, n))| format!("{k} of {n} {arm}")).collect::<Vec<_>>().join(", "),
            p.block.key.power_limits_w
        )],
        None => Vec::new(),
    };
    warnings.extend(build_warnings);
    warnings.extend(hardware(inputs)?);
    Ok(warnings)
}

/// The driver the block's GPU samples report (one per host); None when none reports it.
pub(super) fn drivers(b: &Block) -> Option<Vec<String>> {
    let d: BTreeSet<&str> = b.gpu_before.iter().chain(&b.gpu_after).filter_map(|g| g.driver.as_deref()).collect();
    (!d.is_empty()).then(|| d.into_iter().map(str::to_string).collect())
}

/// The cards' UUIDs ordered by bus ID, so enumeration order does not matter; None unless every card has both.
pub(super) fn cards(i: &Input) -> Option<Vec<String>> {
    let mut c: Vec<(&str, &str)> =
        i.gpus.iter().map(|g| Some((g.pci_bus_id.as_deref()?, g.uuid.as_deref()?))).collect::<Option<_>>()?;
    c.sort_unstable();
    (!c.is_empty()).then(|| c.into_iter().map(|(_, uuid)| uuid.to_string()).collect())
}

/// Every card's link width after the last pass, sorted (which card is which is `cards`' rule); None unless all known.
pub(super) fn widths(b: &Block) -> Option<Vec<String>> {
    let mut w: Vec<u32> = b.gpu_after.iter().map(|g| g.pcie_width).collect::<Option<_>>()?;
    w.sort_unstable();
    (!w.is_empty()).then(|| w.into_iter().map(|x| format!("x{x}")).collect())
}

/// The hardware blocks must share where both know it: the driver, the cards and the after-pass link width (link
/// generation and an idle width drop with the load, so neither is compared). Unknown in a block (an older sonde-llm,
/// a field nvidia-smi did not report) is a warning naming the field, never a refusal and never the GPU-state waiver's.
pub(super) fn hardware(inputs: &[Input]) -> Result<Vec<String>, String> {
    let moved =
        |b: &Block| !b.gpu_before.is_empty() && !b.gpu_after.is_empty() && b.gpu_before.len() != b.gpu_after.len();
    if let Some(i) = inputs.iter().find(|i| moved(&i.block)) {
        let (before, after) = (i.block.gpu_before.len(), i.block.gpu_after.len());
        return Err(format!("{}: the GPU count changed during the block ({before} before, {after} after)", i.name));
    }
    type Of = fn(&Input) -> Option<Vec<String>>;
    let fields: [(&str, Of); 3] = [
        ("the GPU driver", |i| drivers(&i.block)),
        ("the GPU card set (UUIDs by bus ID)", cards),
        ("the after-pass PCIe link width", |i| widths(&i.block)),
    ];
    let mut warnings = Vec::new();
    for (what, of) in fields {
        let values: Vec<(&Input, Option<Vec<String>>)> = inputs.iter().map(|i| (i, of(i))).collect();
        let mut known = values.iter().filter_map(|(i, v)| Some((i, v.as_ref()?)));
        if let Some((p, pv)) = known.next()
            && let Some((i, v)) = known.find(|(_, v)| *v != pv)
        {
            let (a, b) = (pv.join(", "), v.join(", "));
            let why = "a hardware change between blocks would pass for the arms' difference";
            return Err(format!("{what} differs: {a} in {}, {b} in {} ({why})", p.name, i.name));
        }
        let mut by_arm: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
        for (i, v) in &values {
            let e = by_arm.entry(i.block.arm.as_str()).or_default();
            e.0 += usize::from(v.is_none());
            e.1 += 1;
        }
        if by_arm.values().any(|&(unknown, _)| unknown > 0) {
            warnings.push(format!(
                "{what} unknown in {} blocks (an older sonde-llm, or nvidia-smi gave no value): not compared there, \
                 so a change in it could pass for the arms' difference",
                by_arm.iter().map(|(arm, (u, n))| format!("{u} of {n} {arm}")).collect::<Vec<_>>().join(", ")
            ));
        }
    }
    Ok(warnings)
}

/// A block's GPU state must be known (unless waived), keep its power limits through the block, and show no throttle
/// reason outside normal operation.
pub(super) fn gpu_state(i: &Input, waive: bool) -> Result<(), String> {
    let b = &i.block;
    let all = || b.gpu_before.iter().map(|g| ("before", g)).chain(b.gpu_after.iter().map(|g| ("after", g)));
    let unknown = if b.key.power_limits_w.is_empty() || b.gpu_before.is_empty() || b.gpu_after.is_empty() {
        Some("no GPU state recorded (telemetry.nvidia_smi off, or nvidia-smi failed)")
    } else if b.key.power_limits_w.iter().any(Option::is_none) || all().any(|(_, g)| g.power_limit_w.is_none()) {
        Some("a GPU reported no power limit")
    } else if all().any(|(_, g)| g.throttle_reasons.is_none()) {
        Some("a GPU reported no throttle reasons")
    } else {
        None
    };
    if let Some(why) = unknown
        && !waive
    {
        return Err(format!(
            "{}: {why}, so the arms' power caps and clock throttling are unknown: record GPU state \
             (telemetry.nvidia_smi) or pass --waive-gpu-state",
            i.name
        ));
    }
    let after = |g: &GpuState| b.gpu_after.iter().find(|a| a.index == g.index);
    for g in &b.gpu_before {
        if let Some(a) = after(g)
            && a.power_limit_w.is_some()
            && g.power_limit_w.is_some()
            && a.power_limit_w != g.power_limit_w
        {
            return Err(format!(
                "{}: GPU {}'s power limit changed during the block ({:?} W before, {:?} W after)",
                i.name, g.index, g.power_limit_w, a.power_limit_w
            ));
        }
    }
    for (when, g) in all() {
        let Some(raw) = &g.throttle_reasons else { continue };
        let digits = raw.trim().trim_start_matches("0x").trim_start_matches("0X");
        let bits = u64::from_str_radix(digits, 16)
            .map_err(|_| format!("{}: GPU {}'s throttle reasons {raw:?} are not a hex bitmask", i.name, g.index))?;
        let abnormal = bits & !BENIGN_THROTTLE;
        if abnormal != 0 {
            let mut names: Vec<String> =
                THROTTLE_NAMES.iter().filter(|(bit, _)| abnormal & bit != 0).map(|(_, n)| n.to_string()).collect();
            let unknown = abnormal & !THROTTLE_NAMES.iter().fold(0, |m, (bit, _)| m | bit);
            if unknown != 0 {
                names.push(format!("unrecognized reason {unknown:#x}"));
            }
            return Err(format!(
                "{}: GPU {} was throttled {when} the block ({}; reasons {raw}): its clocks were held down for a cause \
                 the other blocks may not share",
                i.name,
                g.index,
                names.join(", ")
            ));
        }
    }
    Ok(())
}

/// The rule every block was measured under, copied into each and matching its hash.
pub(super) fn rule_of(inputs: &[Input]) -> Result<VerdictConfig, String> {
    for i in inputs {
        let Some(cfg) = &i.block.verdict else {
            return Err(format!(
                "{}: the block carries no copy of bench.verdict (measured by an older sonde-llm): re-measure it",
                i.name
            ));
        };
        if sha256_json(cfg) != i.block.key.verdict_sha256 {
            return Err(format!("{}: the block's copy of bench.verdict does not match its verdict_sha256", i.name));
        }
    }
    Ok(inputs[0].block.verdict.clone().expect("checked above"))
}

/// The rule the blocks are read under: their own, or with `--guard` over a flatness rule a guard whose every margin is
/// at least `GUARD_MARGIN`. A guard rule reads the same with or without the flag.
pub(super) fn read_as(own: VerdictConfig, flag: bool) -> (VerdictConfig, Option<Guard>) {
    if own.guard {
        let g = Guard { margin: own.margin, source: GuardSource::Rule, blocks_margin: None };
        return (own, Some(g));
    }
    if !flag {
        return (own, None);
    }
    let lifted = VerdictConfig {
        margin: own.margin.max(GUARD_MARGIN),
        shape_margins: own.shape_margins.iter().map(|(k, m)| (k.clone(), m.max(GUARD_MARGIN))).collect(),
        guard: true,
        ..own.clone()
    };
    let g = Guard { margin: lifted.margin, source: GuardSource::Flag, blocks_margin: Some(own.margin) };
    (lifted, Some(g))
}

/// Blocks with one index must have sent the same prompts in both arms.
pub(super) fn same_prompts(base: &[&Input], cand: &[&Input]) -> Result<(), String> {
    for (b, c) in base.iter().zip(cand) {
        for (x, y) in b.block.shapes.iter().zip(&c.block.shapes) {
            if x.prompts_sha256 != y.prompts_sha256 {
                return Err(format!(
                    "block {}, shape {}: the arms sent different prompts (context sized to {} units in {}, {} in {}): a \
                     different tokenizer or template sizes them differently, so the arms did not run the same requests",
                    b.block.block, x.shape.id, x.context_units, b.name, y.context_units, c.name
                ));
            }
        }
    }
    Ok(())
}

/// The boot each arm ran on, after any assumption.
pub(super) struct Boots {
    pub(super) base: Option<String>,
    pub(super) candidate: Option<String>,
}

/// The design from the blocks' boot ids; an assumption only fills in blocks that carry none, and never contradicts
/// those that do.
pub(super) fn design(
    base: &[&Input],
    cand: &[&Input],
    assume: Option<BootAssumption>,
) -> Result<(Design, Boots), String> {
    let ids = |a: &[&Input]| -> (BTreeSet<String>, Vec<String>) {
        let known = a.iter().filter_map(|i| i.block.boot.as_ref().map(|b| b.id.clone())).collect();
        let missing = a.iter().filter(|i| i.block.boot.is_none()).map(|i| i.name.clone()).collect();
        (known, missing)
    };
    let ((bk, bm), (ck, cm)) = (ids(base), ids(cand));
    for (label, known) in [(&base[0].block.arm, &bk), (&cand[0].block.arm, &ck)] {
        if known.len() > 1 {
            return Err(format!(
                "the {label} blocks ran on {} boots ({}): replicated boots are out of scope, since pooling pairs \
                 clustered by boot would understate the error; compare inside one boot, or one boot per arm",
                known.len(),
                known.iter().cloned().collect::<Vec<_>>().join(", ")
            ));
        }
    }
    let (b, c) = (bk.into_iter().next(), ck.into_iter().next());
    let same = match (&b, &c) {
        (Some(x), Some(y)) => Some(x == y),
        _ => None,
    };
    let missing: Vec<String> = bm.into_iter().chain(cm).collect();
    if !missing.is_empty() && assume.is_none() {
        return Err(format!(
            "{} carry no boot id, so the design cannot be read from the blocks: pass --boot-id to measure, or say \
             which design ran with --assume-same-boot or --assume-different-boots",
            missing.join(", ")
        ));
    }
    let design = match (assume, same) {
        (None, Some(true)) | (Some(BootAssumption::SameBoot), Some(true) | None) => Design::SameBoot,
        (None, Some(false)) | (Some(BootAssumption::DifferentBoots), Some(false) | None) => Design::OneBootPerArm,
        (None, None) => unreachable!("blocks without a boot id need an assumption, checked above"),
        (Some(a), Some(_)) => {
            return Err(format!(
                "--assume-{} contradicts the boot ids the blocks carry (base {}, candidate {})",
                if a == BootAssumption::SameBoot { "same-boot" } else { "different-boots" },
                b.as_deref().unwrap_or("?"),
                c.as_deref().unwrap_or("?")
            ));
        }
    };
    let boots = match design {
        Design::SameBoot => {
            let one = b.or(c);
            Boots { base: one.clone(), candidate: one }
        }
        Design::OneBootPerArm => Boots { base: b, candidate: c },
    };
    Ok((design, boots))
}

/// An image change needs a boot: an arm holds one image, and arms in one boot hold the same one.
pub(super) fn one_image(base: &[&Input], cand: &[&Input], design: Design) -> Result<(), String> {
    let digests =
        |a: &[&Input]| -> BTreeSet<String> { a.iter().filter_map(|i| i.block.key.image_digest.clone()).collect() };
    let list = |d: &BTreeSet<String>| d.iter().cloned().collect::<Vec<_>>().join(", ");
    let (b, c) = (digests(base), digests(cand));
    for (a, d) in [(base, &b), (cand, &c)] {
        if d.len() > 1 {
            return Err(format!(
                "the {} blocks ran {} image digests ({}): an image change needs a boot, so the arm ran on more than \
                 one; compare inside one boot, or one boot per arm",
                a[0].block.arm,
                d.len(),
                list(d)
            ));
        }
    }
    if design == Design::SameBoot && !b.is_empty() && !c.is_empty() && b != c {
        return Err(format!(
            "the arms ran different images ({} {}, {} {}), which one process cannot: the same-boot design (one boot \
             id, or --assume-same-boot) would drop the boot floor their separate boots need; give each arm its own \
             --boot-id",
            base[0].block.arm,
            list(&b),
            cand[0].block.arm,
            list(&c)
        ));
    }
    Ok(())
}

pub(super) fn floor_missing(shape: &str, boots: &Boots, e: String) -> String {
    format!(
        "{e}. The arms ran on different boots (base {}, candidate {}), so every shape needs \
         bench.verdict.boot_floors.{shape} = {{\"sd\": ..., \"boots\": ...}} in the profile before measuring (blocks \
         copy the rule). To calibrate: measure one build on several boots with the same seed and block layout, take \
         sd = √2 × the standard deviation of the boots' mean ln(statistic), pass noise kept in, and boots = their \
         count; or compare both arms inside one boot",
        boots.base.as_deref().unwrap_or("?"),
        boots.candidate.as_deref().unwrap_or("?")
    )
}

/// When a cross-boot `BootFloor` declares a `calibration` binding, verify its five binding keys against this shape's
/// actual deciding statistic, class, shape definition hash and base build (`model`, `image_digest`). Legacy
/// shape-only floors (`calibration: None`) remain accepted for backwards compatibility.
pub(super) fn floor_calibration_mismatch(
    id: &str,
    cfg: &VerdictConfig,
    statistic: Statistic,
    block: &Block,
    base: &Block,
) -> Option<String> {
    let cal = cfg.boot_floors.get(id).and_then(|f| f.calibration.as_ref())?;
    let shape_cfg = &measured(block, id).shape;
    let shapes: Vec<&crate::schema::ShapeConfig> = block.shapes.iter().map(|m| &m.shape).collect();
    let continuous_usage = [true, false].into_iter().find(|&cu| {
        sha256_json(&json!({"shapes": shapes, "skip_steps": block.skip_steps, "continuous_usage": cu}))
            == block.key.shapes_sha256
    });
    let shape_sha = continuous_usage
        .map(|cu| sha256_json(&json!({"shape": shape_cfg, "skip_steps": block.skip_steps, "continuous_usage": cu})));
    let mut mismatched = Vec::new();
    if cal.statistic != statistic {
        mismatched.push(format!("statistic (calibrated {:?}, deciding {:?})", cal.statistic, statistic));
    }
    if cal.class != block.class {
        mismatched.push(format!("class (calibrated {}, block {})", cal.class.as_str(), block.class.as_str()));
    }
    if shape_sha.as_deref() != Some(cal.shape_sha256.as_str()) {
        mismatched.push("shape_sha256".to_string());
    }
    if cal.model != base.key.model {
        mismatched.push(format!("model (calibrated {:?}, base {:?})", cal.model, base.key.model));
    }
    if base.key.image_digest.as_deref() != Some(cal.image_digest.as_str()) {
        mismatched.push("image_digest".to_string());
    }
    (!mismatched.is_empty()).then(|| {
        format!(
            "{id}: boot floor calibration does not match this run in {}: recalibrate the boot floor for this \
             statistic, class, shape and base build, or compare inside one boot",
            mismatched.join(", ")
        )
    })
}
