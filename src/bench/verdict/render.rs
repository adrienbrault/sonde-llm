use super::*;

pub(super) fn duration(seconds: f64) -> String {
    match seconds {
        s if s >= 3600.0 => format!("{:.1} h", s / 3600.0),
        s if s >= 60.0 => format!("{:.0} min", s / 60.0),
        s => format!("{s:.0} s"),
    }
}

/// One line per pair dropped for a void cell: the shape, the block index and which arm's cell is void.
pub(super) fn dropped_lines(v: &Verdict) -> Vec<String> {
    let mut out = Vec::new();
    for s in &v.shapes {
        let ks: BTreeSet<u32> = s.void.base.iter().chain(&s.void.candidate).copied().collect();
        for k in ks {
            let mut arms = Vec::new();
            if s.void.base.contains(&k) {
                arms.push("base");
            }
            if s.void.candidate.contains(&k) {
                arms.push("candidate");
            }
            out.push(format!("{} block {k} ({} void)", s.id, arms.join(", ")));
        }
    }
    out
}

/// The MORE estimate as one line: the hard first look for a shape still short of it, how many further pairs at this
/// variance would decide, or that no look within the cap would for a named shape. None when no undecided shape can
/// look further (MORE for another reason, such as unsettled acceptance).
pub(super) fn pairs_note(v: &Verdict) -> Option<String> {
    // Only MORE has a next pair to estimate; a FAIL at the physical cap already names its own next step.
    if v.outcome != Outcome::More {
        return None;
    }
    let lookable = |s: &ShapeVerdict| {
        matches!(s.decision.map(|l| l.decision), None | Some(Decision::Undecided)) && s.d.len() < v.max_pairs
    };
    let pending: Vec<&ShapeVerdict> =
        v.shapes.iter().filter(|s| s.decision.is_none() && s.d.len() < v.max_pairs).collect();
    let undecided: Vec<&ShapeVerdict> = v
        .shapes
        .iter()
        .filter(|s| s.decision.map(|l| l.decision) == Some(Decision::Undecided) && s.d.len() < v.max_pairs)
        .collect();
    let undecidable: Vec<&ShapeVerdict> = undecided.iter().copied().filter(|s| s.pairs_to_decide.is_none()).collect();
    let need = |s: &ShapeVerdict| -> Option<usize> {
        match s.decision.map(|l| l.decision) {
            None => Some(v.min_pairs.saturating_sub(s.d.len())),
            Some(Decision::Undecided) => s.pairs_to_decide.map(|total| total.saturating_sub(s.d.len())),
            _ => None,
        }
    };
    let rest = pending.iter().chain(undecided.iter()).filter_map(|s| need(s)).max();
    if !undecidable.is_empty() {
        let ids = undecidable.iter().map(|s| s.id.as_str()).collect::<Vec<_>>().join(", ");
        let mut out = format!("not decidable within the cap of {} pairs at this variance for {ids}", v.max_pairs);
        if let Some(k) = rest {
            out.push_str(&format!("; ≈{k} more pair(s) for the rest"));
        }
        return Some(out);
    }
    match v.next.as_ref().and_then(|n| n.pairs_estimate) {
        Some(k) if !pending.is_empty() && undecided.is_empty() => {
            Some(format!("≈{k} more pair(s) to reach the first look at {} pairs", v.min_pairs))
        }
        Some(k) => Some(format!("≈{k} more pair(s) to decide at this variance")),
        None if v.shapes.iter().any(lookable) => {
            Some(format!("not decidable within the cap of {} pairs at this variance", v.max_pairs))
        }
        None => None,
    }
}

/// The verdict for a terminal: one row per shape, then the controls, the outcome, the next pair and the warnings.
pub fn terminal(v: &Verdict) -> String {
    let mut out = header(v) + "\n";
    out.push_str(&format!(
        "{:<16} {:<10} {:<10} {:>8} {:>7} {:>6}  {:<17} {:>8} {:>9} {:>8} {:>6} {:>10}  flags\n",
        "shape",
        "decision",
        "all pairs",
        "d %",
        "±h %",
        "pairs",
        "statistic",
        "step %",
        "tok/step %",
        "decode %",
        "lag1",
        "stalls b/c"
    ));
    for s in &v.shapes {
        let r = Row::of(s, v.max_pairs);
        out.push_str(&format!(
            "{:<16} {:<10} {:<10} {:>8} {:>7} {:>6}  {:<17} {:>8} {:>9} {:>8} {:>6} {:>10}  {}\n",
            r.id, r.decision, r.all, r.d, r.h, r.pairs, r.statistic, r.step, r.tps, r.decode, r.lag1, r.stalls, r.flags
        ));
    }
    for line in dropped_lines(v) {
        out.push_str(&format!("dropped: {line}\n"));
    }
    for c in &v.controls {
        out.push_str(&format!(
            "A/A {} {} ({} blocks, later half against earlier): {} ({} ±{:.2} %)\n",
            c.arm,
            c.shape,
            c.blocks,
            c.look.decision,
            pct(c.look.mean),
            c.look.half_width * 100.0
        ));
    }
    out.push_str(&format!("outcome: {}\n", v.outcome.as_str()));
    for r in &v.reasons {
        out.push_str(&format!("  - {r}\n"));
    }
    if let Some(speed) = v.speed {
        out.push_str(&format!("speed: {}\n", speed.as_str()));
    }
    if let Some(f) = &v.fidelity {
        out.push_str(&format!("fidelity: {}: {} ({})\n", f.path, f.status, fidelity_line(f)));
    }
    if let Some(next) = &v.next {
        out.push_str(&format!("next: block {}: measure {}\n", next.block, next.arms.join(", then ")));
    }
    if let Some(note) = pairs_note(v) {
        out.push_str(&format!("pairs: {note}\n"));
    }
    for w in &v.warnings {
        out.push_str(&format!("warning: {w}\n"));
    }
    for n in &v.notes {
        out.push_str(&format!("note: {n}\n"));
    }
    out.push_str(LEGEND);
    out.push('\n');
    out
}

pub(super) const LEGEND: &str = "d: ln(candidate / base) of the deciding statistic per pair, signed so positive is faster, \
                      mean shown x100 (about %); ±h: the half-width at the decision's look, with z times the boot \
                      floor's upper bound across boots; decision: frozen at the first decided look (a gain shape looks past \
                      flat), pending before the first look; all pairs: the look on every pair so far; step and \
                      tok/step: the same mean log ratio of the stall-free step time (positive: faster steps) and of \
                      tokens per step (per-stream decode is their quotient); decode: the same mean log ratio of \
                      per-stream decode tok/s; lag1: lag-1 autocorrelation of d, which the rule assumes is near 0.";

pub(super) fn header(v: &Verdict) -> String {
    let design = match v.design {
        Design::SameBoot => format!("same boot ({})", v.base.boot.as_deref().unwrap_or("assumed")),
        Design::OneBootPerArm => format!(
            "one boot per arm ({} {}, {} {}; boot floors at their 95 % bound; paired blocks up to {} apart)",
            v.base.label,
            v.base.boot.as_deref().unwrap_or("assumed"),
            v.candidate.label,
            v.candidate.boot.as_deref().unwrap_or("assumed"),
            duration(v.arm_gap_s.unwrap_or(0.0))
        ),
    };
    let mut h = format!(
        "verdict: {} ({} blocks) against {} ({} blocks), seed {}, class {}, {design}; {} pairs, looks {} to {}",
        v.base.label,
        v.base.blocks,
        v.candidate.label,
        v.candidate.blocks,
        v.seed,
        v.class.as_str(),
        v.pairs,
        v.min_pairs,
        v.max_pairs
    );
    if v.inboot {
        h.push_str("; in-boot mode");
    }
    if let Some(m) = v.metric {
        h.push_str(&format!("; metric {}", m.as_str()));
        if v.auto_step {
            h.push_str(" (auto, telemetry.step_ms)");
        }
    }
    if !v.gain_shapes.is_empty() {
        h.push_str(&format!("; gain shapes {}", v.gain_shapes.join(", ")));
    }
    if let Some(g) = &v.guard {
        let mut margins = format!("{:.2} %", g.margin * 100.0);
        for s in v.shapes.iter().filter(|s| s.margin != g.margin) {
            margins.push_str(&format!(", {} {:.2} %", s.id, s.margin * 100.0));
        }
        let source = match (g.source, g.blocks_margin) {
            (GuardSource::Flag, Some(m)) => {
                format!("read with --guard; the blocks' rule: flat within {:.2} %", m * 100.0)
            }
            _ => "bench.verdict.guard".to_string(),
        };
        h.push_str(&format!("\nrule: regression guard, margin {margins} ({source})"));
    }
    for (what, b, c) in
        [("model", &v.base.models, &v.candidate.models), ("image", &v.base.image_digests, &v.candidate.image_digests)]
    {
        if b != c {
            h.push_str(&format!("\n{what}: {} {}, {} {}", v.base.label, b.join(" "), v.candidate.label, c.join(" ")));
        }
    }
    h
}

/// One shape's cells, as text.
pub(super) struct Row {
    id: String,
    decision: String,
    all: String,
    d: String,
    h: String,
    pairs: String,
    statistic: &'static str,
    step: String,
    tps: String,
    decode: String,
    lag1: String,
    stalls: String,
    flags: String,
}

impl Row {
    fn of(s: &ShapeVerdict, max: usize) -> Row {
        let opt = |x: Option<f64>| x.map_or_else(|| "—".to_string(), |x| format!("{:+.2}", x * 100.0));
        let dec = |l: Option<LookRecord>| l.map_or_else(|| "pending".to_string(), |l| l.decision.to_string());
        let mut flags: Vec<String> = s.flags.base.iter().map(|f| format!("base:{f}")).collect();
        flags.extend(s.flags.candidate.iter().map(|f| format!("candidate:{f}")));
        Row {
            id: s.id.clone(),
            decision: dec(s.decision),
            all: dec(s.all_pairs),
            d: opt(s.decision.map(|l| l.mean)),
            h: s.decision.map_or_else(|| "—".to_string(), |l| format!("{:.2}", l.half_width * 100.0)),
            pairs: format!("{}/{max}", s.decision.map_or(s.d.len(), |l| l.pairs)),
            statistic: s.statistic.label(),
            step: opt(s.step),
            tps: opt(s.tokens_per_step),
            decode: opt(s.decode),
            lag1: s.lag1.map_or_else(|| "—".to_string(), |r| format!("{r:+.2}")),
            stalls: format!("{}/{}", s.stalls.base, s.stalls.candidate),
            flags: if flags.is_empty() { "-".into() } else { flags.join(",") },
        }
    }
}

/// The verdict as Markdown: the same table, outcome, next pair and warnings.
pub fn to_markdown(v: &Verdict) -> String {
    let esc = |s: &str| s.replace('|', "\\|");
    let mut out = format!("# Verdict: {}\n\n{}\n\n", v.outcome.as_str(), esc(&header(v)).replace('\n', "  \n"));
    out.push_str(
        "| Shape | Decision | All pairs | d (%) | ±h (%) | Pairs | Statistic | Step (%) | Tokens/step (%) | \
         Decode (%) | Lag-1 | Stalls base/candidate | Flags |\n|---|---|---|--:|--:|--:|---|--:|--:|--:|--:|--:|---|\n",
    );
    for s in &v.shapes {
        let r = Row::of(s, v.max_pairs);
        out.push_str(&format!(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |\n",
            esc(&r.id),
            r.decision,
            r.all,
            r.d,
            r.h,
            r.pairs,
            r.statistic,
            r.step,
            r.tps,
            r.decode,
            r.lag1,
            r.stalls,
            esc(&r.flags)
        ));
    }
    let dropped = dropped_lines(v);
    if !dropped.is_empty() {
        out.push_str("\nDropped pairs (a void cell is not evidence):\n\n");
        for line in dropped {
            out.push_str(&format!("- {line}\n"));
        }
    }
    if !v.controls.is_empty() {
        out.push_str("\nSame-arm controls (later half against earlier):\n\n");
        for c in &v.controls {
            out.push_str(&format!(
                "- {} {} ({} blocks): {} ({} ±{:.2} %)\n",
                esc(&c.arm),
                esc(&c.shape),
                c.blocks,
                c.look.decision,
                pct(c.look.mean),
                c.look.half_width * 100.0
            ));
        }
    }
    if !v.reasons.is_empty() {
        out.push_str("\nWhy:\n\n");
        for r in &v.reasons {
            out.push_str(&format!("- {}\n", esc(r)));
        }
    }
    if let Some(speed) = v.speed {
        out.push_str(&format!("\nSpeed: {}.\n", speed.as_str()));
    }
    if let Some(f) = &v.fidelity {
        out.push_str(&format!("\nFidelity: {} — {} ({}).\n", esc(&f.path), f.status, esc(&fidelity_line(f))));
    }
    if let Some(next) = &v.next {
        out.push_str(&format!("\nNext: block {}: measure {}.\n", next.block, esc(&next.arms.join(", then "))));
    }
    if let Some(note) = pairs_note(v) {
        out.push_str(&format!("\nPairs to decide: {note}.\n"));
    }
    for (title, lines) in [("Warnings", &v.warnings), ("Notes", &v.notes)] {
        if !lines.is_empty() {
            out.push_str(&format!("\n{title}:\n\n"));
            for l in lines {
                out.push_str(&format!("- {}\n", esc(l)));
            }
        }
    }
    out.push_str(&format!("\n{LEGEND}\n"));
    out
}
