//! The short Markdown view of a plan, rendered from the typed plan so a renamed field cannot render as `null`.

use super::Plan;
use super::evidence::Observed;
use super::table::wire;

fn or_none(t: String) -> String {
    if t.is_empty() { "none".to_string() } else { t }
}

fn secs(x: Option<f64>) -> String {
    x.map_or("unknown".into(), |x| format!("{x:.1} s"))
}

/// A log ratio as a percentage change.
fn pct(x: Option<f64>) -> String {
    x.map_or("—".into(), |d| format!("{:+.1} %", (d.exp() - 1.0) * 100.0))
}

fn observed(x: &Observed) -> String {
    let (dec, ttft) = (pct(x.decode_log_ratio), pct(x.ttft_log_ratio));
    format!("{}: decode {dec}, TTFT {ttft} over {} pair(s), {}", x.source, x.pairs, x.label)
}

pub fn to_markdown(p: &Plan) -> String {
    let (d, e, inp) = (&p.decision, &p.estimate, &p.inputs);
    let mut o = vec![format!("# Experiment plan: {} vs {}", inp.base, inp.candidate), String::new()];
    o.push(format!("- **{}** ({}): {}.", wire(&d.readiness), d.meaning, or_none(d.reasons.join(", "))));
    if !d.conditional.is_empty() {
        o.push(format!("- Conditional on {}.", d.conditional.join(", ")));
    }
    let limits = match d.objective_limits.join(", ") {
        l if l.is_empty() => {
            "no limit the plan can see; score still needs verdict PASS, every pair usable, no covered \
                              regression and the objective met"
                .to_string()
        }
        l => l,
    };
    o.push(format!("- Score objective ({}) at best `{}`: {limits}.", inp.objective.as_str(), d.objective_best));
    let share = if p.coverage.share.is_finite() { p.coverage.share } else { 0.0 };
    o.push(format!(
        "- {}, class {}, seed `{}`, pairs {}..{} ({}). Coverage {:.1} % of the workload weight; uncovered: {}.",
        wire(&inp.boot_layout),
        p.blocks.class.map_or("none", |k| k.as_str()),
        inp.seed,
        e.pairs_low,
        e.pairs_high,
        e.pairs_source,
        share * 100.0,
        or_none(p.coverage.uncovered.join(", "))
    ));
    o.extend([
        "".into(),
        "| cell | selected | prompts, cache, statistic | runner | readiness | s per block | observed |".into(),
    ]);
    o.push("|---|---|---|---|---|---|---|".into());
    for c in &p.cells {
        let obs: Vec<String> = c.observed.iter().map(observed).collect();
        let state = wire(&c.runner.state);
        let runner = c.runner.command.as_ref().map_or_else(|| state.clone(), |cmd| format!("{state}: `{cmd}`"));
        o.push(format!(
            "| {}{} | {} | {}, {}, {} | {runner} | {} | base {}, candidate {} | {} |",
            c.shape,
            if c.guard { " (kept)" } else { "" },
            if c.selected { "yes" } else { "no" },
            wire(&c.prompts),
            wire(&c.cache),
            wire(&c.statistic),
            wire(&c.readiness),
            secs(c.cost_per_block.base.seconds),
            secs(c.cost_per_block.candidate.seconds),
            or_none(obs.join("; "))
        ));
    }
    o.extend(["".into(), "## Faults".into(), String::new()]);
    for f in &p.faults {
        let shape = f.shape.as_ref().map_or(String::new(), |x| format!(" {x}"));
        o.push(format!("- `{}` ({}){shape}: {}", f.code, wire(&f.severity), f.detail));
    }
    if !p.boots.shapes.is_empty() {
        o.extend(["".into(), "## Boot floors".into(), String::new()]);
    }
    for f in &p.boots.shapes {
        let r = &f.required;
        let bind = match (r.statistic, r.class) {
            (Some(s), Some(k)) => format!("{}, class {}", wire(&s), k.as_str()),
            _ => "no deciding statistic and class".into(),
        };
        let off = f
            .mismatched
            .as_ref()
            .filter(|m| !m.is_empty())
            .map_or(String::new(), |m| format!("; differs in {}", m.join(", ")));
        o.push(format!(
            "- {}: {}{off}. Binding: {bind}, shape_sha256 `{}`, base model {}, base image {}.",
            f.shape, f.floor, r.shape_sha256, r.model, r.image_digest
        ));
    }
    o.extend(["".into(), "## Estimate".into(), String::new()]);
    let budget = e.budget_s / 60.0;
    o.push(format!(
        "- First look, {} pairs: {}; at {} pairs: {}. Budget {budget:.0} min: fits {}.",
        e.pairs_low, e.low.text, e.pairs_high, e.high.text, e.fits_budget
    ));
    for c in &e.components {
        o.push(format!(
            "- `{}`: {} per {} × {} ({}; {})",
            c.name,
            secs(c.seconds),
            c.per,
            c.count_low,
            c.label,
            c.source
        ));
    }
    if let Some(cal) = &e.calibration {
        let (per_boot, all) = (&cal.per_boot.text, &cal.total.text);
        o.push(format!("- Calibration, apart from the run: {} boots × ({per_boot}) = {all}.", cal.boots));
    }
    let n = &p.next;
    o.extend(["".into(), "## Next".into(), String::new()]);
    o.push(format!("`{}`: {}. Buys: {}.", n.action, n.detail, n.buys));
    o.extend(["".into(), "## Limits".into(), String::new()]);
    o.extend(p.limits.iter().map(|l| format!("- {l}")));
    o.push(format!("\nEvidence: {} file(s); verdict {}.", p.evidence.files.len(), p.evidence.verdict));
    o.join("\n") + "\n"
}
