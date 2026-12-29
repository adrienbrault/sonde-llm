//! `card-data.json`: the measured fields of a recipe-cards `Recipe`, under its own key names so they merge without
//! translation, and the merge itself (`render --card-recipe`), which writes an existing recipe back with exactly those
//! fields replaced and recipe-cards' own `validateRecipe` checks on them, ported.
//!
//! Every value is a receipt field, rounded as the card displays it: rates at [`PRECISION`] decimals (written to
//! `one.precision` and `many.precision`, so bars and chart show them as rounded here), token counts and watts whole,
//! TTFT as `410 ms` under a second and `1.42 s` from one up. recipe.md's Headline table prints the same [`Numbers`].

use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use super::charts::fmt_depth_tick;
use super::{Artefact, Selection, fmt_num, fmt_secs, measured_on, sorted_cells, streams};
use crate::bench::receipt::{Cell, CellKind, Receipt, fmt_depth};

pub const FILE: &str = "card-data.json";
/// Decimals of every rate in the card data.
pub const PRECISION: usize = 1;
/// What the floor cells measure: dataset prompts behind a fresh prefix, answers of reasoning length.
pub const FLOOR_LABEL: &str = "fresh prompts";
/// What the ceiling cells measure: decode on cached code prompts.
pub const CEILING_LABEL: &str = "cached code";
const ONE_METRIC: &str = "decode tok/s per stream, p50";

/// The keys the card data owns inside each object of a recipe: set from the card data, or removed where it has none
/// (a `conc.peak` measured at other levels must not outlive them). `source` and `method` are replaced, `power` whole
/// when the receipt recorded limits; every other key keeps its value and position.
pub const OWNED: [(&str, &[&str]); 5] = [
    ("one", &["agents", "metric", "precision", "kinds", "rate", "ttft"]),
    ("many", &["agents", "sum", "each", "ttft", "precision"]),
    ("conc", &["x", "sum", "each", "peak"]),
    ("depth", &["src", "prefill", "decode"]),
    ("provenance", &["receiptSha256", "imageDigest", "tool", "createdUtc"]),
];

/// One bar of the one-agent panel: per-stream decode p50 at one stream.
#[derive(Debug, Clone, PartialEq)]
pub struct Bar {
    pub label: &'static str,
    pub rate: f64,
    /// Prompt and answer tokens, compact, e.g. `2K + 1,024`.
    pub note: Option<String>,
    /// The cell preempted inside the cell: its rate carries the capacity-bound label.
    pub bound: bool,
}

/// One concurrency level of the chart.
#[derive(Debug, Clone, PartialEq)]
pub struct Point {
    pub agents: u32,
    /// Decode aggregate.
    pub sum: f64,
    /// Per-stream decode p50.
    pub each: f64,
    /// The cell preempted inside the cell: its rate carries the capacity-bound label.
    pub bound: bool,
}

/// The card's numbers, rounded as it displays them.
#[derive(Debug, Clone, PartialEq)]
pub struct Numbers {
    /// The floor at one stream, then the ceiling at one stream when measured.
    pub one: Vec<Bar>,
    /// TTFT p50 of the floor at one stream.
    pub one_ttft: String,
    /// Floor cells by streams; the last is the many-agents headline.
    pub conc: Vec<Point>,
    /// TTFT p50 of the last floor cell.
    pub many_ttft: String,
    /// The ceiling at every floor level, else None.
    pub peak: Option<Vec<Point>>,
    /// (measured prompt tokens p50, input tok/s) of every prefill cell; a ramp step's rate is over its appended tokens.
    pub prefill: Vec<(u64, f64)>,
}

impl Numbers {
    /// None for a receipt that is not `qualify` (a sweep has no cells; a screen receipt is not for publication); Err
    /// names what a qualify receipt lacks for a card.
    pub fn of(r: &Receipt) -> Result<Option<Numbers>, String> {
        if r.mode != "qualify" {
            return Ok(None);
        }
        let cells = sorted_cells(r);
        let sel = Selection::of(r);
        let floors: Vec<&Cell> =
            cells.iter().copied().filter(|c| c.kind == CellKind::Floor && !c.id.starts_with("sampled@")).collect();
        if let Some(w) = floors.windows(2).find(|w| w[0].concurrency == w[1].concurrency) {
            return Err(format!("two floor cells at {} ({} and {})", streams(w[0].concurrency), w[0].id, w[1].id));
        }
        let floor1 =
            sel.floor_one.ok_or("no floor cell at one stream, which gives the card its one-agent rate and TTFT")?;
        let mut one = vec![bar(FLOOR_LABEL, floor1)?];
        // The ceiling is the optional second bar and series: a ceiling cell without its rates is left out.
        one.extend(sel.ceiling_one.and_then(|c| bar(CEILING_LABEL, c).ok()));
        let conc = floors.iter().map(|c| point(c)).collect::<Result<Vec<_>, _>>()?;
        let last = sel.floor_widest.expect("the floor at one stream is a floor cell");
        let peak = conc
            .iter()
            .map(|p| {
                let ceiling = cells.iter().find(|c| c.kind == CellKind::Ceiling && c.concurrency == p.agents)?;
                point(ceiling).ok()
            })
            .collect();
        let mut prefill: Vec<(u64, f64)> = cells
            .iter()
            .filter(|c| c.kind == CellKind::Prefill)
            .filter_map(|c| Some((c.prompt_tokens_p50?.round() as u64, round(c.prefill_tok_s?))))
            .collect();
        prefill.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
        Ok(Some(Numbers { one, one_ttft: ttft(floor1)?, conc, many_ttft: ttft(last)?, peak, prefill }))
    }

    /// The many-agents headline: the floor cell with the most streams.
    pub fn many(&self) -> &Point {
        self.conc.last().expect("a floor cell at one stream at least")
    }
}

/// `card-data.json` for a qualify receipt (None for any other mode). `receipt_bytes` are the receipt file as read,
/// whose sha256 the provenance records.
pub fn data(r: &Receipt, receipt_bytes: &[u8]) -> Result<Option<Value>, String> {
    let Some(n) = Numbers::of(r)? else {
        return Ok(None);
    };
    let many = n.many();
    let sums = |ps: &[Point]| ps.iter().map(|p| p.sum).collect::<Vec<_>>();
    let eachs = |ps: &[Point]| ps.iter().map(|p| p.each).collect::<Vec<_>>();
    let mut conc = json!({
        "x": n.conc.iter().map(|p| p.agents).collect::<Vec<_>>(),
        "sum": sums(&n.conc),
        "each": eachs(&n.conc),
    });
    if let Some(peak) = &n.peak {
        conc["peak"] = json!({ "label": CEILING_LABEL, "sum": sums(peak), "each": eachs(peak) });
    }
    let kinds: Vec<Value> = n
        .one
        .iter()
        .map(|b| {
            let label = if b.bound { format!("{}{}", b.label, super::CAPACITY_BOUND) } else { b.label.to_string() };
            match &b.note {
                Some(note) => json!([label, b.rate, note]),
                None => json!([label, b.rate]),
            }
        })
        .collect();
    // One-stream decode measured on the prefill ramp, so the card's Decode-at-depth chart has data instead of a note.
    let decode: Vec<Value> = sorted_cells(r)
        .into_iter()
        .filter(|c| c.kind == CellKind::Prefill)
        .filter_map(|c| Some((c.prompt_tokens_p50?.round() as u64, round(c.decode_tok_s_p50?))))
        .map(|(tokens, rate)| json!([tokens, rate]))
        .collect();
    let depth_src = match sorted_cells(r).into_iter().find(|c| c.kind == CellKind::Prefill) {
        Some(c) => format!("{} · cold prefill, {}", measured_on(r), streams(c.concurrency)),
        None => measured_on(r).to_string(),
    };
    let mut card = json!({
        "source": measured_on(r),
        "method": method(r, &n),
        "one": {
            "agents": 1,
            "metric": ONE_METRIC,
            "precision": PRECISION,
            "kinds": kinds,
            "rate": n.one[0].rate,
            "ttft": n.one_ttft,
        },
        "many": {
            "agents": many.agents,
            "sum": many.sum,
            "each": many.each,
            "ttft": n.many_ttft,
            "precision": PRECISION,
        },
        "conc": conc,
        "depth": {
            "src": depth_src,
            "prefill": n.prefill.iter().map(|(tokens, rate)| json!([tokens, rate])).collect::<Vec<_>>(),
            "decode": decode,
        },
    });
    if let Some(p) = power(r) {
        card["power"] = p;
    }
    card["provenance"] = json!({
        "receiptSha256": hex::encode(Sha256::digest(receipt_bytes)),
        "imageDigest": r.recipe.image_digest,
        "tool": r.tool,
        "createdUtc": r.created_utc,
    });
    Ok(Some(card))
}

/// Optional context passed when syncing an external `recipe-cards` JSON from a staged qualify receipt.
#[derive(Debug, Clone, Default)]
pub struct CardContext<'a> {
    /// Parsed `sonde-llm kl` JSON report (e.g. sibling `kl.json` or `--kl`).
    pub kl: Option<&'a Value>,
    /// Repo-relative results directory for this release, e.g. `bench/results/2026-12-21-r2`.
    pub results_rel: Option<&'a str>,
}

/// Like [`merge`], and also refreshes the recipe-cards display fields that derive from the receipt, KL report, and
/// results directory (`pool`, `depth.decodeNote`, `facts`, `setup`, `kpis`, `evals`, `provenance.*`, `headline.results`)
/// while preserving custom short labels (`fresh 2K`, `depth.src` suffix after ` · `).
pub fn merge_with_context(
    recipe: Value,
    card: &Value,
    receipt: &Receipt,
    ctx: &CardContext<'_>,
) -> Result<Value, String> {
    // Remember custom human labels before the standard merge replaces `one.kinds` and `depth.src`.
    let prev_kind_labels: Vec<Option<String>> = recipe
        .pointer("/one/kinds")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().map(|row| row.get(0).and_then(Value::as_str).map(str::to_string)).collect())
        .unwrap_or_default();
    let prev_depth_suffix: Option<String> = recipe
        .pointer("/depth/src")
        .and_then(Value::as_str)
        .and_then(|s| s.split_once(" · ").map(|(_, tail)| tail.to_string()));

    let mut merged = merge(recipe, card)?;
    let cells = sorted_cells(receipt);
    let sel = Selection::of(receipt);
    let date = measured_on(receipt);

    // 1. Preserve custom `one.kinds[i][0]` labels (e.g. "fresh 2K") when no capacity-bound suffix was added.
    if let Some(kinds) = merged.pointer_mut("/one/kinds").and_then(Value::as_array_mut) {
        for (i, row) in kinds.iter_mut().enumerate() {
            let new_lbl = row.get(0).and_then(Value::as_str).unwrap_or("");
            if !new_lbl.contains(super::CAPACITY_BOUND)
                && let Some(Some(old_lbl)) = prev_kind_labels.get(i)
                && !old_lbl.is_empty()
                && old_lbl != "old kind"
                && !old_lbl.contains(super::CAPACITY_BOUND)
            {
                row[0] = Value::String(old_lbl.clone());
            }
        }
    }

    // 2. Preserve custom `depth.src` suffix (updating only the leading date).
    if let Some(tail) = prev_depth_suffix
        && let Some(depth_obj) = merged.get_mut("depth").and_then(Value::as_object_mut)
    {
        depth_obj.insert("src".into(), Value::String(format!("{date} · {tail}")));
    }

    // 3. Refresh numeric `pool` from `receipt.kv_pool_tokens`.
    if let Some(pool) = receipt.kv_pool_tokens
        && merged.get("pool").is_some_and(Value::is_number)
    {
        merged["pool"] = json!(pool);
    }

    let ceil_widest = cells.iter().copied().filter(|c| c.kind == CellKind::Ceiling).max_by_key(|c| c.concurrency);
    let floor_long = cells.iter().copied().filter(|c| c.kind == CellKind::FloorLong).max_by_key(|c| c.concurrency);
    let prefills: Vec<&Cell> = cells.iter().copied().filter(|c| c.kind == CellKind::Prefill).collect();

    // 4. Refresh `depth.decodeNote` when it follows the `X tok/s summed` format.
    if let Some(c_max) = ceil_widest
        && let (Some(csum), Some(ceach)) = (c_max.decode_aggregate_tok_s, c_max.decode_tok_s_p50)
        && let Some(note_arr) = merged.pointer_mut("/depth/decodeNote").and_then(Value::as_array_mut)
        && note_arr.first().and_then(Value::as_str).is_some_and(|s| s.contains("tok/s summed"))
    {
        let line1 = if let Some(fl) = floor_long
            && let Some(lsum) = fl.decode_aggregate_tok_s
        {
            let ldepth = fl
                .long_prompt_tokens
                .map(|t| fmt_depth(t.round() as u64))
                .or_else(|| fl.depth_label())
                .unwrap_or_else(|| "long".into());
            format!(
                "{} tok/s summed · {} mixed {ldepth} c{}",
                fmt_num(round(csum), 1),
                fmt_num(round(lsum), 1),
                fl.concurrency
            )
        } else {
            format!("{} tok/s summed · {} agents", fmt_num(round(csum), 1), c_max.concurrency)
        };
        let cdepth = c_max
            .prompt_tokens_p50
            .map(|t| fmt_depth(t.round() as u64))
            .or_else(|| c_max.depth_label())
            .unwrap_or_else(|| "64K".into());
        let cmax_tok = c_max.max_tokens.map(|m| fmt_num(m as f64, 0)).unwrap_or_else(|| "2,048".into());
        let line2 = format!("{} tok/s each · {cdepth} cached + {cmax_tok} each", fmt_num(round(ceach), 1));
        *note_arr = vec![json!(line1), json!(line2)];
    }

    // 5. Refresh recognized `facts` rows: `[value, label]`.
    if let Some(facts) = merged.get_mut("facts").and_then(Value::as_array_mut) {
        for row in facts.iter_mut() {
            let Some(arr) = row.as_array_mut() else { continue };
            let Some(label) = arr.get(1).and_then(Value::as_str).map(str::to_string) else { continue };
            let lower = label.to_ascii_lowercase();
            if lower.contains("fresh") && lower.contains("summed") {
                if let Some(last) = sel.floor_widest
                    && let Some(sum) = last.decode_aggregate_tok_s
                {
                    arr[0] = json!(fmt_num(round(sum), 1));
                }
            } else if lower.contains("cached") && lower.contains("summed") {
                if let Some(c_max) = ceil_widest
                    && let Some(sum) = c_max.decode_aggregate_tok_s
                {
                    arr[0] = json!(fmt_num(round(sum), 1));
                    if let Some(ptok) = c_max.prompt_tokens_p50 {
                        let cdepth = fmt_depth(ptok.round() as u64);
                        arr[1] = json!(format!("cached {cdepth} code · summed · {} agents", c_max.concurrency));
                    }
                }
            } else if lower.contains("gpu kv")
                && let Some(pool) = receipt.kv_pool_tokens
            {
                arr[0] = json!(format!("{:.2}M", pool as f64 / 1_000_000.0));
            }
        }
    }

    // 6. Refresh recognized `setup` rows: `[label, detail]`.
    if let Some(setup) = merged.get_mut("setup").and_then(Value::as_array_mut) {
        for row in setup.iter_mut() {
            let Some(arr) = row.as_array_mut() else { continue };
            let Some(label) = arr.first().and_then(Value::as_str).map(str::to_string) else { continue };
            let lower = label.to_ascii_lowercase();
            if lower.contains("cached code") {
                if let Some(c_max) = ceil_widest
                    && let (Some(sum), Some(each)) = (c_max.decode_aggregate_tok_s, c_max.decode_tok_s_p50)
                {
                    let cdepth =
                        c_max.prompt_tokens_p50.map(|t| fmt_depth(t.round() as u64)).unwrap_or_else(|| "64K".into());
                    arr[0] = json!(format!("{cdepth} cached code · {} agents", c_max.concurrency));
                    arr[1] = json!(format!("{} each · {} sum tok/s", fmt_num(round(each), 1), fmt_num(round(sum), 1)));
                }
            } else if lower.contains("prompt")
                && let Some(target_k) = parse_leading_k(&label)
                && let Some(pcell) = match_prefill_cell(&prefills, target_k)
                && let (Some(ttft_s), Some(dec)) = (pcell.ttft_s_p50, pcell.decode_tok_s_p50)
            {
                let pdepth = pcell
                    .prompt_tokens_p50
                    .map(|t| fmt_depth(t.round() as u64))
                    .unwrap_or_else(|| format!("{target_k}K"));
                if let Some((_, rest)) = label.split_once(" prompt") {
                    arr[0] = json!(format!("{pdepth} prompt{rest}"));
                }
                arr[1] = json!(format!("{:.1} s first token · {} tok/s decode", ttft_s, fmt_num(round(dec), 1)));
            }
        }
    }

    // 7. Refresh recognized `kpis` rows: `[value, label]`.
    if let Some(kpis) = merged.get_mut("kpis").and_then(Value::as_array_mut) {
        for row in kpis.iter_mut() {
            let Some(arr) = row.as_array_mut() else { continue };
            let Some(label) = arr.get(1).and_then(Value::as_str).map(str::to_string) else { continue };
            let lower = label.to_ascii_lowercase();
            if lower.contains("prefill tok/s")
                && let Some((_, tail)) = label.rsplit_once(" · ")
                && let Some(target_k) = parse_leading_k(tail)
                && let Some(pcell) = match_prefill_cell(&prefills, target_k)
                && let Some(rate) = pcell.prefill_tok_s
            {
                arr[0] = json!(fmt_num(rate.round(), 0));
                if target_k >= 700
                    && let Some(ptok) = pcell.prompt_tokens_p50
                {
                    let pdepth = fmt_depth(ptok.round() as u64);
                    if let Some((head, _)) = label.rsplit_once(" · ") {
                        arr[1] = json!(format!("{head} · {pdepth}"));
                    }
                }
            } else if lower.contains("fresh")
                && lower.contains("sum tok/s")
                && let Some(n_agents) = parse_agents_count(&label)
                && let Some(fcell) = cells
                    .iter()
                    .copied()
                    .find(|c| c.kind == CellKind::Floor && !c.id.starts_with("sampled@") && c.concurrency == n_agents)
                && let Some(sum) = fcell.decode_aggregate_tok_s
            {
                arr[0] = json!(fmt_num(round(sum), 1));
            } else if lower.contains("decode step p50")
                && let Some(n_agents) = parse_agents_count(&label)
                && let Some(fcell) = cells
                    .iter()
                    .copied()
                    .find(|c| c.kind == CellKind::Floor && !c.id.starts_with("sampled@") && c.concurrency == n_agents)
                && let Some(step) = fcell.step_ms_p50
            {
                arr[0] = json!(format!("{:.1} ms", step));
            }
        }
    }

    // 8. Refresh `evals` from KL report when provided.
    if let Some(kl) = ctx.kl
        && let Some(evals) = merged.get_mut("evals").and_then(Value::as_object_mut)
        && let Some(items) = evals.get_mut("items").and_then(Value::as_array_mut)
    {
        let mean_kl = kl.get("mean_kl").and_then(Value::as_f64);
        let top1 = kl.get("top1_agreement").and_then(Value::as_f64);
        let code_top1 = kl
            .get("categories")
            .and_then(Value::as_array)
            .and_then(|cats| cats.iter().find(|c| c.get("category").and_then(Value::as_str) == Some("code")))
            .and_then(|c| c.get("top1_agreement").and_then(Value::as_f64));
        for row in items.iter_mut() {
            let Some(arr) = row.as_array_mut() else { continue };
            let Some(label) = arr.get(1).and_then(Value::as_str).map(str::to_string) else { continue };
            if label.contains("Live vLLM KL")
                && let Some(v) = mean_kl
            {
                arr[0] = json!(format!("{v:.4}"));
            } else if label.contains("Top-1 agreement")
                && let Some(v) = top1
            {
                arr[0] = json!(format!("{:.2}%", v * 100.0));
                if let Some(ct) = code_top1 {
                    arr[1] = json!(format!("Top-1 agreement ({:.2}% code)", ct * 100.0));
                }
            }
        }
    }

    // 9. Refresh `provenance` result paths and `headline.results` when `results_rel` is provided.
    if let Some(rel) = ctx.results_rel {
        let rel = rel.trim_end_matches('/');
        if let Some(prov) = merged.get_mut("provenance").and_then(Value::as_object_mut) {
            for key in ["recipeResults", "cachedCode", "qualityBasis", "pool", "hardware", "longDecode"] {
                if let Some(val) = prov.get(key).and_then(Value::as_str)
                    && let Some(updated) = replace_results_dir(val, rel)
                {
                    prov.insert(key.into(), Value::String(updated));
                }
            }
        }
        if let Some(hl) = merged.get_mut("headline").and_then(Value::as_object_mut)
            && hl.contains_key("results")
        {
            hl.insert("results".into(), Value::String(rel.to_string()));
        }
    }

    let broken = invariants(&merged);
    if broken.is_empty() { Ok(merged) } else { Err(broken.join("; ")) }
}

fn parse_leading_k(s: &str) -> Option<u64> {
    let trimmed = s.trim();
    let digits: String = trimmed.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        return None;
    }
    let rest = &trimmed[digits.len()..];
    if rest.starts_with('K') || rest.starts_with('k') { digits.parse().ok() } else { None }
}

fn parse_agents_count(s: &str) -> Option<u32> {
    let idx = s.find(" agent")?;
    let prefix = s[..idx].trim_end();
    let token = prefix.rsplit(|c: char| !c.is_ascii_digit()).next()?;
    token.parse().ok()
}

fn match_prefill_cell<'a>(prefills: &[&'a Cell], target_k: u64) -> Option<&'a Cell> {
    if prefills.is_empty() {
        return None;
    }
    if target_k >= 700 {
        return prefills.iter().copied().max_by_key(|c| c.prompt_tokens_p50.map_or(0, |t| t.round() as u64));
    }
    let target_toks = target_k * 1024;
    prefills.iter().copied().min_by_key(|c| {
        let actual = c.depth_tokens().or_else(|| c.prompt_tokens_p50.map(|t| t.round() as u64)).unwrap_or(0);
        actual.abs_diff(target_toks)
    })
}

fn replace_results_dir(s: &str, new_rel: &str) -> Option<String> {
    let marker = "bench/results/";
    let start = s.find(marker)?;
    let after = &s[start + marker.len()..];
    let dir_end = after.find('/').unwrap_or(after.len());
    let suffix = &after[dir_end..];
    Some(format!("{}{}{}", &s[..start], new_rel, suffix))
}

/// `recipe` (a recipe-cards recipe) with the card data in place, as [`OWNED`] says; Err names a recipe that cannot
/// take it or a check the result fails.
pub fn merge(mut recipe: Value, card: &Value) -> Result<Value, String> {
    let fields = recipe.as_object_mut().ok_or("the recipe is not a JSON object")?;
    for key in ["source", "method"] {
        fields.insert(key.into(), card[key].clone());
    }
    for (key, owned) in OWNED {
        let target = fields.entry(key).or_insert_with(|| Value::Object(Map::new()));
        let target = target.as_object_mut().ok_or_else(|| format!("the recipe's {key} is not an object"))?;
        for k in owned {
            match card[key].get(k) {
                Some(v) => {
                    target.insert(k.to_string(), v.clone());
                }
                // shift_remove keeps the other keys in place (remove would move the last one into the gap).
                None => {
                    target.shift_remove(*k);
                }
            }
        }
    }
    if let Some(p) = card.get("power") {
        fields.insert("power".into(), p.clone());
    }
    let broken = invariants(&recipe);
    if broken.is_empty() { Ok(recipe) } else { Err(broken.join("; ")) }
}

/// recipe-cards' `validateRecipe` checks that involve the card data's fields, with its messages: the chart's last
/// level is the many-agents headline, and a recipe that sets `one.matchChart` shows bars equal to the chart's
/// one-agent points at the chart's precision. Values compare as JavaScript's `!==` does (a missing key is undefined).
pub fn invariants(r: &Value) -> Vec<String> {
    let at = |path: &str| r.pointer(path);
    let list = |path: &str| at(path).and_then(Value::as_array).map_or(&[][..], Vec::as_slice);
    let (x, sum) = (list("/conc/x"), list("/conc/sum"));
    let mut broken = Vec::new();
    if x.len() != sum.len() {
        broken.push("conc: x and sum lengths differ".to_string());
    }
    if !same(x.last(), at("/many/agents")) {
        broken.push(format!("conc.x: last point {} != many.agents {}", show(x.last()), show(at("/many/agents"))));
    }
    // JavaScript's NaN comparison lets a missing number through; so does this.
    if let (Some(last), Some(headline)) = (sum.last().and_then(Value::as_f64), at("/many/sum").and_then(Value::as_f64))
        && (last - headline).abs() > 0.6
    {
        broken.push(format!("conc.sum: last point {last} != many.sum {headline}"));
    }
    if at("/one/matchChart").is_some_and(truthy) {
        let index = x.iter().position(|v| v.as_f64() == Some(1.0));
        let points: Vec<Option<&Value>> = match index {
            Some(i) => {
                let peak = at("/conc/peak").is_some_and(truthy).then(|| list("/conc/peak/sum").get(i));
                std::iter::once(sum.get(i)).chain(peak).collect()
            }
            None => Vec::new(),
        };
        let kinds = list("/one/kinds");
        if index.is_none()
            || !same(at("/one/rate"), points[0])
            || kinds.len() != points.len()
            || kinds.iter().zip(&points).any(|(kind, point)| !same(kind.get(1), *point))
        {
            broken.push(
                "one: the one-agent rate and bars must match the chart's concurrency-1 points (one.matchChart is set; \
                 card data's bars are per-stream decode p50 and its chart the decode aggregate, so drop matchChart)"
                    .into(),
            );
        }
        if !same(at("/one/precision"), at("/many/precision")) {
            broken.push("one: bars and chart must use the same precision (one.matchChart is set)".into());
        }
    }
    broken
}

/// `card-data.json` and, given an existing recipe, `<id>.json` with the card data merged in. Err only when a recipe
/// is given and cannot be filled, so nothing may be written; without one, a qualify receipt the card cannot be drawn
/// from gives no card data and a note saying why.
pub fn files(
    r: &Receipt,
    receipt_bytes: &[u8],
    recipe: Option<Value>,
) -> Result<(Vec<Artefact>, Option<String>), String> {
    let card = data(r, receipt_bytes);
    let Some(recipe) = recipe else {
        return Ok(match card {
            Ok(Some(card)) => (vec![artefact(FILE, &card)], None),
            Ok(None) => (Vec::new(), None),
            Err(why) => (Vec::new(), Some(format!("{FILE} not written: {why}"))),
        });
    };
    let card = card?.ok_or_else(|| format!("card data comes from a qualify receipt, not mode {}", r.mode))?;
    let id = recipe.get("id").and_then(Value::as_str).ok_or("the recipe has no string id")?.to_string();
    let name = format!("{id}.json");
    // The id names the output file: a path or a clash with card-data.json would write somewhere else.
    let plain = id.chars().all(|c| c.is_ascii_alphanumeric() || "._-".contains(c));
    if id.is_empty() || id.starts_with('.') || !plain || name == FILE {
        return Err(format!("recipe id {id:?} is not a plain file name other than {FILE}"));
    }
    let merged = merge(recipe, &card)?;
    Ok((vec![artefact(FILE, &card), artefact(&name, &merged)], None))
}

/// Pretty JSON with two-space indents and a final newline, as recipe-cards keeps its recipes.
fn artefact(file_name: &str, v: &Value) -> Artefact {
    let mut bytes = serde_json::to_vec_pretty(v).expect("a JSON value serializes");
    bytes.push(b'\n');
    Artefact { file_name: file_name.into(), bytes }
}

fn bar(label: &'static str, c: &Cell) -> Result<Bar, String> {
    let rate = c.decode_tok_s_p50.ok_or_else(|| format!("{} has no decode p50", c.id))?;
    Ok(Bar { label, rate: round(rate), note: tokens_in_out(c), bound: c.capacity_bound() })
}

fn point(c: &Cell) -> Result<Point, String> {
    let sum = c.decode_aggregate_tok_s.ok_or_else(|| format!("{} has no decode aggregate", c.id))?;
    let each = c.decode_tok_s_p50.ok_or_else(|| format!("{} has no decode p50", c.id))?;
    Ok(Point { agents: c.concurrency, sum: round(sum), each: round(each), bound: c.capacity_bound() })
}

fn ttft(c: &Cell) -> Result<String, String> {
    c.ttft_s_p50.map(fmt_ttft).ok_or_else(|| format!("{} has no TTFT p50", c.id))
}

/// `2K + 1,024` from a cell's depth and max tokens; None when it has neither. The depth axis is already compact in
/// the charts, so the bars use the same depth label (`64K`, not `65,540`) and the answer length stays exact.
fn tokens_in_out(c: &Cell) -> Option<String> {
    let depth = c.depth_label();
    match (depth.or_else(|| c.prompt_tokens_p50.map(fmt_depth_tick)), c.max_tokens) {
        (Some(depth), Some(max)) => Some(format!("{depth} + {}", fmt_num(max as f64, 0))),
        (Some(depth), None) => Some(depth),
        (None, Some(max)) => Some(format!("+ {}", fmt_num(max as f64, 0))),
        (None, None) => None,
    }
}

/// One line on what was measured: each bar's prompts, the chart's levels, the cold prefill sizes.
fn method(r: &Receipt, n: &Numbers) -> String {
    let cells = sorted_cells(r);
    let mut parts: Vec<String> = n
        .one
        .iter()
        .map(|b| b.note.as_ref().map_or_else(|| b.label.to_string(), |note| format!("{} {note}", b.label)))
        .collect();
    let levels: Vec<String> = n.conc.iter().map(|p| p.agents.to_string()).collect();
    parts.push(format!("{} agent{}", levels.join(", "), if levels == ["1"] { "" } else { "s" }));
    let bound: Vec<String> = n.conc.iter().filter(|p| p.bound).map(|p| p.agents.to_string()).collect();
    if !bound.is_empty() {
        parts.push(format!("capacity-bound at {} agent{}", bound.join(", "), if bound == ["1"] { "" } else { "s" }));
    }
    // One compact range rather than a cell per rung: `prefill 4K→256K` keeps the footer on one line.
    let depths: Vec<u64> =
        cells.iter().filter(|c| c.kind == CellKind::Prefill).filter_map(|c| c.depth_tokens()).collect();
    if let (Some(first), Some(last)) = (depths.first(), depths.last()) {
        let span =
            if first == last { fmt_depth(*first) } else { format!("{}→{}", fmt_depth(*first), fmt_depth(*last)) };
        parts.push(format!("prefill {span}"));
    }
    parts.join(" · ")
}

/// Configured limits only (a receipt records no draw): totals are upper bounds, energy is hidden. None unless every
/// GPU has a limit.
fn power(r: &Receipt) -> Option<Value> {
    let limits: Vec<u64> =
        r.hardware.gpus.iter().map(|g| g.power_limit_w.map(|w| w.round() as u64)).collect::<Option<_>>()?;
    let first = *limits.first()?;
    let total: u64 = limits.iter().sum();
    let note = match limits.as_slice() {
        [w] => format!("{w} W cap"),
        [w, rest @ ..] if rest.iter().all(|x| x == w) => format!("{w} W cap per card"),
        _ => format!("{} caps", limits.iter().map(|w| format!("{w} W")).collect::<Vec<_>>().join(" / ")),
    };
    let mut p = json!({ "g0": first, "g1": limits.get(1).copied().unwrap_or(0) });
    // The card reads two GPUs from g0 and g1, any other count from perGpu.
    if limits.len() != 2 {
        p["perGpu"] = json!(limits);
    }
    for (key, value) in [
        ("limits", json!(limits)),
        ("approx", json!(false)),
        ("mark", json!("")),
        ("label", json!("Configured GPU limits")),
        ("note", json!(note)),
        ("at", json!({ "one": ["≤", total], "many": ["≤", total] })),
        ("hideEnergy", json!(true)),
        ("configuredOnly", json!(true)),
    ] {
        p[key] = value;
    }
    Some(p)
}

/// `x` at [`PRECISION`] decimals, rounded as [`fmt_num`] rounds it, so a table shows the same digits.
fn round(x: f64) -> f64 {
    format!("{:.PRECISION$}", x + 0.0).parse().expect("a formatted float parses")
}

/// `410 ms` under a second, `1.42 s` from one up, at three significant figures as [`fmt_secs`] gives them.
pub(crate) fn fmt_ttft(s: f64) -> String {
    let ms = s * 1000.0;
    if ms < 999.5 { format!("{} ms", fmt_secs(ms)) } else { format!("{} s", fmt_secs(s)) }
}

/// JavaScript's `===` on JSON values: absent equals only absent, numbers compare by value.
fn same(a: Option<&Value>, b: Option<&Value>) -> bool {
    match (a, b) {
        (Some(Value::Number(x)), Some(Value::Number(y))) => x.as_f64() == y.as_f64(),
        (Some(Value::Array(_) | Value::Object(_)), _) | (_, Some(Value::Array(_) | Value::Object(_))) => false,
        (a, b) => a == b,
    }
}

/// JavaScript truthiness of a present value.
fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|x| x != 0.0 && !x.is_nan()),
        Value::String(s) => !s.is_empty(),
        Value::Array(_) | Value::Object(_) => true,
    }
}

fn show(v: Option<&Value>) -> String {
    v.map_or_else(|| "undefined".into(), Value::to_string)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Receipt {
        serde_json::from_str(include_str!("../../tests/fixtures/sample_receipt.json")).unwrap()
    }

    fn card() -> Value {
        data(&sample(), b"receipt").unwrap().unwrap()
    }

    #[test]
    fn ttft_reads_in_milliseconds_under_a_second() {
        assert_eq!(fmt_ttft(0.41), "410 ms");
        assert_eq!(fmt_ttft(0.0407), "40.7 ms");
        assert_eq!(fmt_ttft(0.9996), "1.00 s");
        assert_eq!(fmt_ttft(1.42), "1.42 s");
        assert_eq!(fmt_ttft(38.2), "38.2 s");
    }

    #[test]
    fn rates_round_as_the_tables_print_them() {
        for x in [0.05, 0.15, 84.95, 331.749, 9090.25] {
            assert_eq!(fmt_num(round(x), PRECISION), fmt_num(x, PRECISION), "{x}");
        }
    }

    #[test]
    fn the_card_data_passes_its_own_checks_and_each_check_bites() {
        assert_eq!(invariants(&card()), Vec::<String>::new());
        type Spoil = fn(&mut Value);
        let broken: [(&str, Spoil); 5] = [
            ("x and sum lengths differ", |c| c["conc"]["sum"].as_array_mut().unwrap().push(json!(1.0))),
            ("last point 4 != many.agents 8", |c| {
                c["conc"]["x"].as_array_mut().unwrap().pop();
            }),
            ("last point 331.7 != many.sum 331", |c| c["many"]["sum"] = json!(331.0)),
            ("must match the chart's concurrency-1 points", |c| c["one"]["matchChart"] = json!(true)),
            ("same precision", |c| {
                c["one"]["matchChart"] = json!(1);
                c["many"]["precision"] = json!(0);
            }),
        ];
        for (needle, spoil) in broken {
            let mut c = card();
            spoil(&mut c);
            let found = invariants(&c);
            assert!(found.iter().any(|e| e.contains(needle)), "{needle}: {found:?}");
        }
        // Within 0.6 of the headline is the same point, as the card's checker allows.
        let mut c = card();
        c["many"]["sum"] = json!(331.2);
        assert!(invariants(&c).is_empty());
    }

    #[test]
    fn match_chart_holds_when_bars_equal_the_one_agent_points() {
        let mut c = card();
        // One bar equal to the chart's first point (as an integer, which JavaScript compares by value), no peak.
        c["conc"]["sum"][0] = json!(88);
        c["one"]["rate"] = json!(88.0);
        c["one"]["kinds"] = json!([["fresh prompts", 88.0]]);
        c["one"]["matchChart"] = json!(true);
        assert_eq!(invariants(&c), Vec::<String>::new());
        // A peak adds the second point, which the bars must then carry too.
        c["conc"]["peak"] = json!({ "sum": [168.9, 1.0, 2.0] });
        assert_eq!(invariants(&c).len(), 1);
        c["one"]["kinds"] = json!([["fresh prompts", 88.0], ["cached code", 168.9]]);
        assert_eq!(invariants(&c), Vec::<String>::new());
    }

    #[test]
    fn power_comes_from_configured_limits_only() {
        let mut r = sample();
        let p = power(&r).unwrap();
        assert_eq!((p["g0"].clone(), p["g1"].clone(), p.get("perGpu")), (json!(575), json!(575), None));
        assert_eq!((p["note"].as_str(), p["at"]["many"].clone()), (Some("575 W cap per card"), json!(["≤", 1150])));
        r.hardware.gpus[1].power_limit_w = Some(600.0);
        r.hardware.gpus.push(r.hardware.gpus[0].clone());
        let p = power(&r).unwrap();
        assert_eq!(
            (p["perGpu"].clone(), p["note"].as_str()),
            (json!([575, 600, 575]), Some("575 W / 600 W / 575 W caps"))
        );
        r.hardware.gpus[2].power_limit_w = None;
        assert_eq!(power(&r), None);
        r.hardware.gpus.clear();
        assert_eq!(power(&r), None);
    }

    #[test]
    fn merge_with_context_updates_all_derived_fields_and_preserves_custom_labels() {
        let mut r = sample();
        r.kv_pool_tokens = Some(4_841_717);
        let bytes = serde_json::to_vec(&r).unwrap();
        let c = data(&r, &bytes).unwrap().unwrap();
        let existing = json!({
            "id": "deepseek-v4.1-flash",
            "source": "2026-12-20",
            "method": "old",
            "pool": 4837270,
            "one": {
                "agents": 1,
                "metric": "decode tok/s per stream, p50",
                "precision": 1,
                "kinds": [["fresh 2K", 194.0, "2K + 1,024"], ["cached code", 314.8, "66K + 2,048"]],
                "rate": 194.0,
                "ttft": "588 ms"
            },
            "many": { "agents": 8, "sum": 100.0, "each": 12.0, "ttft": "999 ms", "precision": 1 },
            "conc": { "x": [1, 4, 8], "sum": [1.0, 2.0, 3.0], "each": [1.0, 2.0, 3.0] },
            "depth": {
                "src": "2026-12-20 · target prompt length, 1 stream",
                "prefill": [[65536, 1000.0]],
                "decode": [[65536, 100.0]],
                "decodeNote": ["999.0 tok/s summed · 8 agents", "10.0 tok/s each · 64K cached + 8,192 each"]
            },
            "facts": [
                ["100.0", "fresh 2K · summed tok/s · 8 agents"],
                ["999.0", "cached 64K code · summed · 8 agents"],
                ["4.83M", "GPU KV tokens · 16 slots"]
            ],
            "kpis": [
                ["1,000", "appended prefill tok/s · 64K"],
                ["100.0", "fresh 2K sum tok/s · 4 agents"]
            ],
            "evals": {
                "kind": "Quality",
                "items": [
                    ["0.0238", "Live vLLM KL (0.0097 weight-only)"],
                    ["94.90%", "Top-1 agreement (98.00% code)"]
                ]
            },
            "provenance": {
                "recipeResults": "https://github.com/example/repo/tree/main/bench/results/2026-12-20-old",
                "cachedCode": "bench/results/2026-12-20-old/qualify.json",
                "gpuMemory": "bench/results/2026-12-15-static/boot-audit.json"
            },
            "headline": { "results": "bench/results/2026-12-20-old" }
        });
        let kl = json!({
            "mean_kl": 0.0248,
            "top1_agreement": 0.9454,
            "categories": [{ "category": "code", "top1_agreement": 0.9819 }]
        });
        let ctx = CardContext { kl: Some(&kl), results_rel: Some("bench/results/2026-12-21-r2") };
        let merged = merge_with_context(existing, &c, &r, &ctx).unwrap();
        assert_eq!(merged["pool"], json!(4_841_717));
        assert_eq!(merged["one"]["kinds"][0][0], json!("fresh 2K"));
        assert_eq!(merged["depth"]["src"], json!(format!("{} · target prompt length, 1 stream", measured_on(&r))));
        assert_eq!(merged["facts"][2][0], json!("4.84M"));
        assert_eq!(merged["evals"]["items"][0][0], json!("0.0248"));
        assert_eq!(merged["evals"]["items"][1][0], json!("94.54%"));
        assert_eq!(merged["evals"]["items"][1][1], json!("Top-1 agreement (98.19% code)"));
        assert_eq!(
            merged["provenance"]["recipeResults"],
            json!("https://github.com/example/repo/tree/main/bench/results/2026-12-21-r2")
        );
        assert_eq!(merged["provenance"]["cachedCode"], json!("bench/results/2026-12-21-r2/qualify.json"));
        assert_eq!(merged["provenance"]["gpuMemory"], json!("bench/results/2026-12-15-static/boot-audit.json"));
        assert_eq!(merged["headline"]["results"], json!("bench/results/2026-12-21-r2"));
    }

    #[test]
    fn floor_deep_and_sampled_cells_render_without_colliding_with_floor_curve() {
        let mut r = sample();
        let floor1 = r.cell("floor@c1").unwrap().clone();
        // A legacy sampled@c1 cell sharing CellKind::Floor must not collide with floor@c1 in card_data.
        let mut sampled1 = floor1.clone();
        sampled1.id = "sampled@c1".into();
        sampled1.decode_tok_s_p50 = Some(70.0);
        // A 128K floor-deep@c1 cell with thinking decode rate renders in markdown and qualify_report cleanly.
        let mut deep = floor1;
        deep.id = "floor-deep@c1".into();
        deep.kind = CellKind::FloorDeep;
        deep.target_tokens = Some(131_072);
        deep.prompt_tokens_p50 = Some(131_200.0);
        deep.cached_tokens_p50 = Some(131_040.0);
        deep.decode_tok_s_p50 = Some(68.4);
        deep.decode_tok_s_p10 = Some(64.2);
        deep.thinking_decode_tok_s_p50 = Some(66.1);
        deep.thinking_decode_tok_s_p10 = Some(62.5);
        r.cells.push(sampled1);
        let mut deep8 = deep.clone();
        deep8.id = "floor-deep@c8".into();
        deep8.concurrency = 8;
        deep8.requests = 16;
        deep8.decode_tok_s_p50 = Some(42.5);
        deep8.decode_aggregate_tok_s = Some(336.0);
        r.cells.push(deep);
        r.cells.push(deep8);

        let card = data(&r, b"receipt").unwrap().unwrap();
        assert_eq!(invariants(&card), Vec::<String>::new());
        let md = super::super::markdown::render(&r, &[]);
        assert!(md.contains("1 agent · deep thinking (128K)") && md.contains("68.4 tok/s"), "{md}");
        assert!(md.contains("8 agents · deep thinking (128K), summed") && md.contains("336.0 tok/s"), "{md}");
        assert!(md.contains("8 agents · deep thinking (128K), each") && md.contains("42.5 tok/s"), "{md}");
        assert!(md.contains("Floor (deep · 128K) · 1 stream"), "{md}");
        assert!(md.contains("Floor (deep · 128K) · 8 streams"), "{md}");
        assert!(md.contains("Thinking decode p50 (tok/s)") && md.contains("66.1"), "{md}");
        let html = super::super::qualify_report::render(&super::super::qualify_report::Input {
            receipt: Some(&r),
            tool_build: "test",
            ..Default::default()
        });
        assert!(html.contains("Floor deep (128K)") && html.contains("68.4") && html.contains("Think tok/s"), "{html}");
        assert!(
            html.contains("Floor deep c8 (128K)") && html.contains("336") && html.contains("42.5 /stream"),
            "{html}"
        );
    }
}
