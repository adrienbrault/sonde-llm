//! Golden snapshots and contracts of the `render` module.
//!
//! After a deliberate rendering change, `UPDATE_GOLDEN=1 cargo test --test render` rewrites the files under
//! `tests/fixtures/render/`; review their diff before committing.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;

use fancy_regex::Regex;
use resvg::usvg;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use sonde_llm::bench::receipt::{CellKind, Hardware, Pressure, Receipt, StopReason};
use sonde_llm::render::{self, Artefact, card, card_data, markdown};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn receipt(name: &str) -> Receipt {
    serde_json::from_str(&std::fs::read_to_string(fixtures().join(name)).unwrap()).unwrap()
}

fn sample() -> Receipt {
    receipt("sample_receipt.json")
}

fn history() -> Vec<Receipt> {
    vec![receipt("render/previous_receipt.json")]
}

/// A fixed provenance stamp, so goldens do not depend on the checkout's build or the receipt fixture's hash.
fn stamp() -> render::Stamp {
    render::Stamp { build: "sonde-llm test build".into(), receipt_sha256: format!("sha256:{}", "0".repeat(64)) }
}

/// Compares `actual` with the committed golden file, or rewrites it under `UPDATE_GOLDEN=1`.
fn golden(name: &str, actual: &[u8]) {
    let path = fixtures().join("render").join(name);
    if std::env::var_os("UPDATE_GOLDEN").is_some() {
        std::fs::write(&path, actual).unwrap();
        return;
    }
    let expected = std::fs::read(&path)
        .unwrap_or_else(|_| panic!("no golden file {name}: run UPDATE_GOLDEN=1 cargo test --test render"));
    if expected != actual {
        let (e, a) = (String::from_utf8_lossy(&expected), String::from_utf8_lossy(actual));
        let line =
            e.lines().zip(a.lines()).position(|(x, y)| x != y).unwrap_or(e.lines().count().min(a.lines().count()));
        panic!("{name} differs from its golden file at line {}; if intended, rerun with UPDATE_GOLDEN=1", line + 1);
    }
}

fn find<'a>(artefacts: &'a [Artefact], name: &str) -> &'a str {
    let a = artefacts.iter().find(|a| a.file_name == name).unwrap_or_else(|| panic!("no artefact {name}"));
    std::str::from_utf8(&a.bytes).unwrap()
}

fn parse_svg(svg: &str) {
    usvg::Tree::from_str(svg, &usvg::Options::default()).unwrap();
}

#[test]
fn artefacts_match_their_golden_files() {
    let r = sample();
    let artefacts = render::artefacts(&r, &history(), &stamp()).unwrap();
    let names: Vec<&str> = artefacts.iter().map(|a| a.file_name.as_str()).collect();
    let card_name = names.iter().find(|n| n.ends_with(".png")).unwrap().to_string();
    assert_eq!(
        names,
        [
            "decode.svg",
            "decode-light.svg",
            "ttft.svg",
            "ttft-light.svg",
            "prefill.svg",
            "prefill-light.svg",
            card_name.as_str(),
            "recipe.md"
        ]
    );
    for a in &artefacts {
        if a.file_name.ends_with(".png") {
            let sha = hex::encode(Sha256::digest(&a.bytes));
            assert_eq!(a.file_name, format!("recipe-card-{}.png", &sha[..8]));
            // Pinned on the platform that wrote it: tiny-skia's float pipelines may round differently on another
            // CPU architecture, while the card SVG golden below holds everywhere.
            golden("recipe-card.png.sha256", format!("{sha}\n").as_bytes());
        } else {
            if a.file_name.ends_with(".svg") {
                parse_svg(std::str::from_utf8(&a.bytes).unwrap());
            }
            golden(&a.file_name, &a.bytes);
        }
    }
    let card_svg = card::svg(&r);
    parse_svg(&card_svg);
    golden("recipe-card.svg", card_svg.as_bytes());
}

#[test]
fn every_chart_carries_the_build_and_receipt_stamp() {
    let (r, bytes) = (sample(), fixture_bytes("sample_receipt.json"));
    let stamp = render::Stamp::of("sonde-llm abc1234", &bytes);
    assert_eq!(stamp.receipt_sha256, format!("sha256:{}", hex::encode(Sha256::digest(&bytes))));
    assert_eq!(stamp.receipt_sha256.strip_prefix("sha256:").unwrap().len(), 64);
    let artefacts = render::artefacts(&r, &[], &stamp).unwrap();
    for a in artefacts.iter().filter(|a| a.file_name.ends_with(".svg")) {
        let svg = std::str::from_utf8(&a.bytes).unwrap();
        assert!(svg.contains(r#"data-sonde-llm-build="sonde-llm abc1234""#), "{}", a.file_name);
        assert!(svg.contains(&format!(r#"data-sonde-llm-receipt="{}""#, stamp.receipt_sha256)), "{}", a.file_name);
    }
    // The same receipt bytes and build give the same SVG bytes; another file changes the binding.
    assert_eq!(render::artefacts(&r, &[], &stamp).unwrap(), artefacts);
    assert_ne!(render::Stamp::of("sonde-llm abc1234", b"another receipt").receipt_sha256, stamp.receipt_sha256);
}

#[test]
fn decode_and_prefill_render_as_800_px_squares_with_whole_subtitles() {
    // They sit side by side at half width in recipe READMEs: square, and drawn on a 625-unit canvas so their text and
    // marks show 1.28 times larger than the wide charts'. Both prefill layouts: one stat tile, and a ramp curve.
    let mut ramp = sample();
    let mut step = ramp.cells.iter().find(|c| c.kind == CellKind::Prefill).unwrap().clone();
    (step.id, step.prompt_tokens_p50, step.cached_tokens_p50, step.prefill_tok_s) =
        ("prefill@128k".into(), Some(131_072.0), Some(65_536.0), Some(5_000.0));
    ramp.cells.push(step);
    for r in [sample(), ramp] {
        let artefacts = render::artefacts(&r, &[], &stamp()).unwrap();
        for name in ["decode.svg", "decode-light.svg", "prefill.svg", "prefill-light.svg"] {
            let svg = find(&artefacts, name);
            let tree = usvg::Tree::from_str(svg, &usvg::Options::default()).unwrap();
            assert_eq!((tree.size().width(), tree.size().height()), (800.0, 800.0), "{name}");
            assert!(svg.contains(r#"viewBox="0 0 625 625""#), "{name}");
            assert!(!svg.contains('…'), "{name} cuts a line short:\n{svg}");
        }
    }
    let sweep = receipt("sweep_receipt.json");
    assert!(find(&render::artefacts(&sweep, &[], &stamp()).unwrap(), "sweep.svg").contains(r#"viewBox="0 0 800 412""#));
}

#[test]
fn charts_are_dark_by_default_and_light_on_request() {
    let r = sample();
    let dark = render::artefacts(&r, &[], &stamp()).unwrap();
    assert!(find(&dark, "decode.svg").contains(render::DARK.surface), "decode.svg is not dark by default");
    assert!(find(&dark, "decode-light.svg").contains(render::LIGHT.surface));

    let light = render::artefacts_with(&r, &[], &[], render::ThemeChoice::Light, &stamp()).unwrap();
    assert!(find(&light, "decode.svg").contains(render::LIGHT.surface));
    assert!(!find(&light, "decode.svg").contains(render::DARK.surface));
    assert!(find(&light, "decode-dark.svg").contains(render::DARK.surface));
}

#[test]
fn card_data_carries_decode_at_depth_and_compact_prompt_labels() {
    let (r, bytes) = (sample(), fixture_bytes("sample_receipt.json"));
    let card = card_data::data(&r, &bytes).unwrap().unwrap();
    assert_eq!(card["one"]["kinds"][0][2], json!("2K + 1,024"));
    assert_eq!(
        card["method"],
        json!("fresh prompts 2K + 1,024 · cached code 64K + 8,192 · 1, 4, 8 agents · prefill 64K")
    );
    // A ramp step with a one-stream decode rate feeds the card's Decode-at-depth chart instead of an empty array.
    let mut ramp = r.clone();
    let mut step = ramp.cells.iter().find(|c| c.kind == CellKind::Prefill).unwrap().clone();
    (step.id, step.prompt_tokens_p50, step.cached_tokens_p50, step.prefill_tok_s, step.decode_tok_s_p50) =
        ("prefill@128k".into(), Some(131_072.0), Some(65_536.0), Some(5_000.0), Some(90.4));
    ramp.cells.push(step);
    let card = card_data::data(&ramp, &bytes).unwrap().unwrap();
    assert_eq!(card["depth"]["decode"], json!([[131_072, 90.4]]));
    assert_eq!(
        card["method"],
        json!("fresh prompts 2K + 1,024 · cached code 64K + 8,192 · 1, 4, 8 agents · prefill 64K→128K")
    );
}

#[test]
fn card_depth_axis_plots_the_measured_prompt_while_labels_name_the_target() {
    let mut r = sample();
    let step = r.cells.iter_mut().find(|c| c.kind == CellKind::Prefill).unwrap();
    step.id = "prefill@485k".into();
    step.target_tokens = Some(496_722);
    step.prompt_tokens_p50 = Some(490_000.0);
    step.prefill_tok_s = Some(4_000.0);
    step.decode_tok_s_p50 = Some(90.4);
    let card = card_data::data(&r, b"").unwrap().unwrap();
    // The chart plots what ran; the target only names the depth in the labels.
    assert_eq!(card["depth"]["prefill"], json!([[490_000, 4000.0]]));
    assert_eq!(card["depth"]["decode"], json!([[490_000, 90.4]]));
    assert!(card["method"].as_str().unwrap().contains("prefill 485K"), "{card}");
}

#[test]
fn card_png_is_1600_by_900_and_byte_identical_across_renders() {
    let r = sample();
    let first = card::png(&r).unwrap();
    assert_eq!(first, card::png(&r).unwrap());
    let reader = png::Decoder::new(std::io::Cursor::new(&first)).read_info().unwrap();
    assert_eq!((reader.info().width, reader.info().height), (1600, 900));
}

#[test]
fn render_all_writes_every_artefact_and_returns_its_path() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("out");
    let paths = render::render_all(&sample(), &[], &stamp(), &out).unwrap();
    let artefacts = render::artefacts(&sample(), &[], &stamp()).unwrap();
    assert_eq!(paths.len(), artefacts.len());
    for (path, a) in paths.iter().zip(&artefacts) {
        assert_eq!(path, &out.join(&a.file_name));
        assert_eq!(std::fs::read(path).unwrap(), a.bytes);
    }
}

#[test]
fn invalid_receipts_are_refused_before_anything_is_written() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("out");
    let mut negative = sample();
    negative.cells[0].decode_tok_s_p50 = Some(-1.0);
    let mut schema = sample();
    schema.schema = "sonde-llm/receipt/v0".into();
    let mut date = sample();
    date.created_utc = "yesterday".into();
    for bad in [&negative, &schema, &date] {
        assert!(render::render_all(bad, &[], &stamp(), &out).is_err());
    }
    let err = render::render_all(&sample(), &[negative], &stamp(), &out).unwrap_err();
    assert!(format!("{err:#}").contains("history receipt 1"), "{err:#}");
    assert!(!out.exists());
}

#[test]
fn a_receipt_without_optional_cells_still_renders() {
    let mut r = sample();
    r.cells.retain(|c| !matches!(c.kind, CellKind::FloorLong | CellKind::Prefill));
    r.determinism = None;
    r.gates.clear();
    r.recipe.engine = None;
    r.recipe.image = None;
    r.recipe.image_digest = None;
    r.recipe.max_model_len = None;
    r.hardware = Hardware::default();
    let artefacts = render::artefacts(&r, &[], &stamp()).unwrap();
    assert!(!artefacts.iter().any(|a| a.file_name.starts_with("prefill")));
    let decode = find(&artefacts, "decode.svg");
    parse_svg(decode);
    assert!(decode.contains("Ceiling") && !decode.contains("Floor + long context"));
    let md = find(&artefacts, "recipe.md");
    assert!(md.contains("Not measured in this run."));
    assert!(md.contains("No gate report in this receipt."));
    assert!(!md.contains("Prefill (tok/s)") && !md.contains("Digest:"));
    let card = card::svg(&r);
    assert!(card.contains("No gate report") && !card.contains("Cold prefill") && !card.contains("Hardware"));
}

#[test]
fn a_receipt_without_rates_still_renders_the_same_bytes() {
    let mut r = sample();
    for c in &mut r.cells {
        (c.max_tokens, c.gen_tokens_p50, c.prompt_tokens_p50) = (None, None, None);
        (c.decode_tok_s_p50, c.decode_tok_s_p10, c.decode_aggregate_tok_s, c.burst_tok_s) = (None, None, None, None);
        (c.step_ms_p50, c.tokens_per_step, c.prefill_tok_s) = (None, None, None);
    }
    let artefacts = render::artefacts(&r, &[], &stamp()).unwrap();
    assert_eq!(artefacts, render::artefacts(&r, &[], &stamp()).unwrap());
    assert!(!artefacts.iter().any(|a| a.file_name.starts_with("decode") || a.file_name.starts_with("prefill")));
    assert!(!find(&artefacts, "recipe.md").contains("Decode aggregate (tok/s)"));
}

#[test]
fn mode_and_failed_requests_are_shown_and_only_a_publishable_receipt_is_green() {
    let mut screen = sample();
    screen.mode = "screen".into();
    screen.cells.iter_mut().for_each(|c| c.errors = 3);
    for a in render::artefacts(&screen, &[], &stamp()).unwrap().iter().filter(|a| a.file_name.ends_with(".svg")) {
        let svg = std::str::from_utf8(&a.bytes).unwrap();
        parse_svg(svg);
        assert!(svg.contains("screen mode"), "{} omits the mode", a.file_name);
        assert!(svg.contains("Failed requests: 3 failed in Floor · 1 stream"), "{} omits the errors", a.file_name);
    }
    let svg = find(&render::artefacts(&sample(), &[], &stamp()).unwrap(), "decode.svg").to_string();
    assert!(svg.contains("qualify mode") && !svg.contains("Failed requests"));

    // Green (GOOD) only when nothing withholds the receipt; passing gates alone are not enough.
    const GOOD: &str = "#0aac23";
    let card = card::svg(&sample());
    assert!(card.contains("Gates PASS") && card.contains(GOOD) && !card.contains("Not publishable"));
    let mut undigested = sample();
    undigested.recipe.image_digest = None;
    for r in [&screen, &undigested] {
        let card = card::svg(r);
        parse_svg(&card);
        assert!(!card.contains(GOOD) && !card.contains("Gates PASS") && card.contains(">Not publishable<"));
        assert!(card.contains(&format!("Not publishable: {}", r.unpublishable()[0])), "{card}");
    }

    // The Markdown says so too, and says nothing for a publishable receipt.
    assert!(markdown::render(&undigested, &[]).contains("**Not publishable:** no sha256 image digest recorded"));
    assert!(!markdown::render(&sample(), &[]).contains("Not publishable"));

    // The progression names each run's mode and failed requests.
    let md = markdown::render(&sample(), &[screen]);
    let row = md.lines().find(|l| l.starts_with("| 2026-12-03 | screen |")).unwrap_or_else(|| panic!("{md}"));
    assert!(row.contains("3 failed in Floor · 1 stream"), "{row}");
    assert!(md.lines().any(|l| l.starts_with("| **2026-12-03** | qualify |") && l.contains("| none |")), "{md}");
}

#[test]
fn a_waived_row_stays_a_fail_with_its_reason_on_the_card_and_in_the_markdown() {
    use sonde_llm::bench::receipt::RowSummary;
    use sonde_llm::release::waiver::Waiver;
    use sonde_llm::schema::Status;
    let mut r = sample();
    let g = &mut r.gates[0];
    (g.status, g.counts.fail) = (Status::Fail, 1);
    let row = RowSummary { layer: "live".into(), id: "chat-canberra".into(), need: "N12".into(), status: Status::Fail };
    g.rows.push(row);
    let w = Waiver {
        receipt_sha256: "ab".repeat(32),
        check: "live/chat-canberra".into(),
        status: None,
        reason: "near-tie accepted".into(),
        waived_utc: "2026-12-08T16:00:00Z".into(),
        command: "release promote".into(),
    };
    let plain = card::svg(&r);
    assert!(plain.contains("Gates FAIL") && plain.contains("Not publishable: the gate report is FAIL"), "{plain}");
    let card = card::svg_with(&r, std::slice::from_ref(&w));
    parse_svg(&card);
    assert!(
        card.contains(">Gates FAIL, waived<") && card.contains("live/chat-canberra FAIL, waived: near-tie accepted")
    );
    assert!(!card.contains("Not publishable") && !card.contains("#0aac23"), "never green: {card}");
    let md = markdown::render_with(&r, &[], std::slice::from_ref(&w));
    assert!(md.contains("**Waived:** live/chat-canberra FAIL, waived: near-tie accepted."), "{md}");
    assert!(md.contains("| gate | live | chat-canberra | N12 | FAIL, waived: near-tie accepted |"), "{md}");
    assert!(!md.contains("Not publishable"), "{md}");
    // Another FAIL beside it is still reported.
    r.gates[0].counts.fail = 2;
    let card = card::svg_with(&r, std::slice::from_ref(&w));
    assert!(
        card.contains(">Gates FAIL<") && card.contains("Not publishable: the gate report is FAIL beyond the waived")
    );

    // A WARN row can also be waived with its own reason and renders as WARN, waived.
    let mut rw = sample();
    let gw = &mut rw.gates[0];
    (gw.status, gw.counts.warn) = (Status::Warn, 1);
    gw.rows.push(RowSummary {
        layer: "cliff".into(),
        id: "host-memory".into(),
        need: "N16".into(),
        status: Status::Warn,
    });
    let ww = Waiver {
        receipt_sha256: "ab".repeat(32),
        check: "cliff/host-memory".into(),
        status: Some(Status::Warn),
        reason: "post-reboot idle cold reclaim".into(),
        waived_utc: "2027-01-01T13:00:00Z".into(),
        command: "release promote".into(),
    };
    let card_w = card::svg_with(&rw, std::slice::from_ref(&ww));
    parse_svg(&card_w);
    assert!(
        card_w.contains(">Gates WARN, waived<")
            && card_w.contains("cliff/host-memory WARN, waived: post-reboot idle cold reclaim"),
        "{card_w}"
    );
    let md_w = markdown::render_with(&rw, &[], std::slice::from_ref(&ww));
    assert!(
        md_w.contains("| gate | cliff | host-memory | N16 | WARN, waived: post-reboot idle cold reclaim |"),
        "{md_w}"
    );
}

#[test]
fn untrusted_text_is_escaped_in_every_artefact() {
    let mut r = sample();
    r.recipe.name = r#"Evil <script>&"quoted"</script>"#.into();
    r.hardware.notes = vec!["a | b <i>".into()];
    let artefacts = render::artefacts(&r, &[], &stamp()).unwrap();
    for a in artefacts.iter().filter(|a| !a.file_name.ends_with(".png")) {
        let text = std::str::from_utf8(&a.bytes).unwrap();
        assert!(!text.contains("<script>") && !text.contains("<i>"), "{} leaks markup", a.file_name);
        if a.file_name.ends_with(".svg") {
            parse_svg(text);
            assert!(text.contains(r#"Evil &lt;script&gt;&amp;"quoted"&lt;/script&gt;"#), "{}", a.file_name);
        }
    }
    let md = find(&artefacts, "recipe.md");
    assert!(md.contains(r#"## Evil &lt;script&gt;&amp;"quoted"&lt;/script&gt;"#));
    assert!(md.contains(r"a \| b &lt;i&gt;"));
    let card = card::svg(&r);
    parse_svg(&card);
    assert!(card.contains("&lt;script&gt;&amp;") && !card.contains("<script>"));
}

#[test]
fn every_number_in_the_markdown_comes_from_a_receipt() {
    let (r, history) = (sample(), history());
    let md = markdown::render(&r, &history);
    let shown = numbers_from_receipts(&md, std::iter::once(&r).chain(&history));
    assert!(shown.contains(&"9,090.2".to_string()) && shown.contains(&"38.2".to_string()), "no measured values");
}

/// Every number `md` shows, after checking each is a value of one of `receipts`.
fn numbers_from_receipts<'a>(md: &str, receipts: impl Iterator<Item = &'a Receipt>) -> Vec<String> {
    // A number is a run of digits not glued to a word (`p50`, `c8`, `N13`, `sha256` are names, not values).
    let number = Regex::new(r"(?<![\w.,])\d+(?:,\d{3})*(?:\.\d+)?").unwrap();
    let mut allowed = BTreeSet::new();
    for receipt in receipts {
        printable(&serde_json::to_value(receipt).unwrap(), &number, &mut allowed);
        // Depth labels round a receipt's target or ID to 1,024-token units (`485K`), so their digits are derived from
        // a receipt value and belong to the allowed set.
        for c in &receipt.cells {
            if let Some(label) = c.depth_label() {
                allowed.extend(number.find_iter(&label).map(|m| m.unwrap().as_str().to_string()));
            }
            if let Some(rt) = c.request_time_s_p50() {
                let s = sonde_llm::render::fmt_secs(rt);
                allowed.extend(number.find_iter(&s).map(|m| m.unwrap().as_str().to_string()));
            }
        }
    }
    let shown: Vec<String> = number.find_iter(md).map(|m| m.unwrap().as_str().to_string()).collect();
    for n in &shown {
        assert!(allowed.contains(n), "{n} in the Markdown is not a receipt value");
    }
    shown
}

#[test]
fn a_sweep_receipt_renders_its_curve_and_no_card() {
    let r = receipt("sweep_receipt.json");
    let artefacts = render::artefacts(&r, &[], &stamp()).unwrap();
    let names: Vec<&str> = artefacts.iter().map(|a| a.file_name.as_str()).collect();
    assert_eq!(names, ["sweep.svg", "sweep-light.svg", "recipe.md"]);
    for a in &artefacts {
        let text = std::str::from_utf8(&a.bytes).unwrap();
        if a.file_name.ends_with(".svg") {
            parse_svg(text);
            // Both panels carry the dashed knee rule and its label; the subtitle names the peak and the stop.
            assert_eq!(text.matches("Knee · 12").count(), 2, "{}", a.file_name);
            assert!(text.contains("stroke-dasharray") && text.contains("Throughput and decode aggregate · tok/s"));
            assert!(text.contains("Per-stream decode p50 · tok/s"), "{}", a.file_name);
            assert!(text.contains("peak 786.9 tok/s throughput at 16 streams · stopped: saturated"), "{}", a.file_name);
            assert!(text.contains("14 streams (refinement): 776.2 tok/s throughput (every token"), "{}", a.file_name);
            assert!(
                text.contains("16 streams: 841.6 tok/s decode aggregate (streams decoding together"),
                "{}",
                a.file_name
            );
            // The unsettled, inconclusive level is drawn hollow in all three of its marks, and the legend says so.
            assert!(text.contains("Flagged level (see table)"), "{}", a.file_name);
            assert_eq!(text.matches(" · flagged: unsettled, inconclusive").count(), 3, "{}", a.file_name);
            golden(&a.file_name, &a.bytes);
        } else {
            golden("sweep-recipe.md", &a.bytes);
        }
    }
    let md = find(&artefacts, "recipe.md");
    assert!(md.contains("### Concurrency sweep") && !md.contains("### Numbers"), "{md}");
    assert!(md.contains("| Throughput (tok/s) | Decode aggregate (tok/s) | Per stream p50 (tok/s)"), "{md}");
    assert!(md.contains("| 14 | 20.0 | 776.2 | 828.8 | 59.2 |") && md.contains("| refined |"), "{md}");
    assert!(md.contains("| unsettled, inconclusive |"), "{md}");
    assert!(md.contains("Knee: 12 streams. Peak: 786.9 tok/s throughput at 16 streams. Stopped: saturated"), "{md}");
    assert!(md.contains("Notes:\n\n- c16: the window closed at 60 s"), "{md}");
    assert!(md.contains("**Not publishable:** mode sweep"), "{md}");
    let shown = numbers_from_receipts(md, std::iter::once(&r));
    assert!(shown.contains(&"750.6".to_string()) && shown.contains(&"802.8".to_string()), "{shown:?}");

    // A sweep whose curve never bent still draws it, with no rule, and says where the knee was not reached.
    let mut flat = r.clone();
    let s = flat.sweep.as_mut().unwrap();
    (s.knee, s.knee_not_reached_above, s.stop_reason) = (None, Some(16), StopReason::LevelsExhausted);
    s.stop_confirmed = false;
    let svg = render::charts::sweep_svg(&flat, &render::LIGHT, &stamp()).unwrap();
    parse_svg(&svg);
    assert!(svg.contains("Knee not reached at c16") && !svg.contains("stroke-dasharray"), "{svg}");
    assert!(svg.contains("stopped: levels_exhausted (not confirmed)"), "{svg}");
    let md = render::markdown::render(&flat, &[]);
    assert!(md.contains("Knee: not reached at c16.") && md.contains("**not confirmed** on the final numbers"), "{md}");
    // Non-sweep receipts draw no sweep chart.
    assert!(render::charts::sweep_svg(&sample(), &render::LIGHT, &stamp()).is_none());
}

/// Every way a receipt value may be printed: numbers at 0 to 3 decimals, grouped or not (TTFT in milliseconds too);
/// digit runs inside receipt strings (dates, tags, notes); and list lengths (folded GPU counts).
fn printable(v: &Value, number: &Regex, out: &mut BTreeSet<String>) {
    fn decimals(x: f64, out: &mut BTreeSet<String>) {
        for d in 0..=3 {
            let plain = format!("{x:.d$}");
            out.insert(grouped(&plain));
            out.insert(plain);
        }
    }
    match v {
        Value::Number(n) => decimals(n.as_f64().unwrap(), out),
        Value::String(s) => out.extend(number.find_iter(s).map(|m| m.unwrap().as_str().to_string())),
        Value::Array(items) => {
            out.insert(items.len().to_string());
            items.iter().for_each(|i| printable(i, number, out));
        }
        Value::Object(map) => {
            for (key, value) in map {
                if let (true, Some(s)) = (key.starts_with("ttft"), value.as_f64()) {
                    decimals(s * 1000.0, out);
                }
                printable(value, number, out);
            }
        }
        Value::Null | Value::Bool(_) => {}
    }
}

fn grouped(plain: &str) -> String {
    let (int, frac) = plain.split_once('.').map_or((plain, None), |(i, f)| (i, Some(f)));
    let digits: Vec<char> = int.chars().collect();
    let mut out = String::new();
    for (i, ch) in digits.iter().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(*ch);
    }
    frac.map_or(out.clone(), |f| format!("{out}.{f}"))
}

fn fixture_bytes(name: &str) -> Vec<u8> {
    std::fs::read(fixtures().join(name)).unwrap()
}

fn card_recipe() -> Value {
    serde_json::from_slice(&fixture_bytes("render/card_recipe.json")).unwrap()
}

/// The binary's exit code and stderr.
fn sonde_llm(args: &[&str]) -> (Option<i32>, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_sonde-llm")).args(args).output().unwrap();
    (out.status.code(), String::from_utf8_lossy(&out.stderr).into_owned())
}

#[test]
fn card_data_matches_its_golden_file_and_the_headline_table_prints_its_numbers() {
    let (r, bytes) = (sample(), fixture_bytes("sample_receipt.json"));
    let (files, note) = card_data::files(&r, &bytes, None).unwrap();
    assert_eq!((files.len(), files[0].file_name.as_str(), note), (1, "card-data.json", None));
    assert_eq!(files, card_data::files(&r, &bytes, None).unwrap().0, "deterministic");
    golden("card-data.json", &files[0].bytes);
    let card: Value = serde_json::from_slice(&files[0].bytes).unwrap();
    assert_eq!(card["provenance"]["receiptSha256"], hex::encode(Sha256::digest(&bytes)));
    assert_eq!(card_data::invariants(&card), Vec::<String>::new());

    let md = markdown::render(&r, &[]);
    let rate = |v: &Value| format!("{} tok/s", grouped(&format!("{:.1}", v.as_f64().unwrap())));
    let text = |v: &Value| v.as_str().unwrap().to_string();
    let many = format!("{} agents", card["many"]["agents"]);
    let mut rows: Vec<(String, String)> = card["one"]["kinds"]
        .as_array()
        .unwrap()
        .iter()
        .map(|k| (format!("1 agent · {}", text(&k[0])), rate(&k[1])))
        .collect();
    rows.extend([
        ("1 agent · first token".into(), text(&card["one"]["ttft"])),
        (format!("{many} · fresh prompts, summed"), rate(&card["many"]["sum"])),
        (format!("{many} · fresh prompts, each"), rate(&card["many"]["each"])),
        (format!("{many} · first token"), text(&card["many"]["ttft"])),
    ]);
    for p in card["depth"]["prefill"].as_array().unwrap() {
        rows.push((format!("Cold prefill · {}K", p[0].as_u64().unwrap() / 1024), rate(&p[1])));
    }
    for (label, value) in rows {
        let row = format!("| {label} | {value} |");
        assert!(md.contains(&row), "{row} missing from\n{md}");
    }
    assert!(md.find("### Headline").unwrap() < md.find("### Numbers").unwrap());
}

#[test]
fn the_headline_labels_a_ramp_step_on_a_cached_prefix_as_an_append_prefill() {
    let mut r = sample();
    let mut step = r.cells.iter().find(|c| c.kind == CellKind::Prefill).unwrap().clone();
    (step.id, step.prompt_tokens_p50, step.cached_tokens_p50, step.prefill_tok_s) =
        ("prefill@128k".into(), Some(131_072.0), Some(65_536.0), Some(5_000.0));
    r.cells.push(step);
    let md = markdown::render(&r, &[]);
    for row in ["| Cold prefill · 64K | 9,090.2 tok/s |", "| Append prefill · 128K | 5,000.0 tok/s |"] {
        assert!(md.contains(row), "{row} missing from\n{md}");
    }
}

#[test]
fn one_depth_label_names_the_id_the_chart_tick_and_the_numbers_table() {
    let mut r = sample();
    {
        let step = r.cells.iter_mut().find(|c| c.kind == CellKind::Prefill).unwrap();
        // A ramp rung: the target is the depth, the measured prompt is beside it in full digits.
        step.id = "prefill@485k".into();
        step.target_tokens = Some(496_722);
        step.prompt_tokens_p50 = Some(490_000.0);
        step.prefill_tok_s = Some(4_000.0);
        // The ID says the same depth in its lower-case spelling, so `diff`/`history` still join on it.
        assert!(step.id.strip_prefix("prefill@").unwrap().eq_ignore_ascii_case("485k"));
    }
    // A second rung makes the chart a curve with depth ticks.
    let mut second = r.cells.iter().find(|c| c.kind == CellKind::Prefill).unwrap().clone();
    second.id = "prefill@128k".into();
    second.target_tokens = Some(131_072);
    second.prompt_tokens_p50 = Some(130_000.0);
    second.prefill_tok_s = Some(5_000.0);
    r.cells.push(second);
    let artefacts = render::artefacts(&r, &[], &stamp()).unwrap();
    let svg = find(&artefacts, "prefill.svg");
    assert!(svg.contains(">485K<"), "no 485K tick in\n{svg}");
    assert!(svg.contains(">128K<"), "no 128K tick in\n{svg}");
    assert!(!svg.contains(">490K<"), "a measured prompt leaked into the depth tick");
    let md = find(&artefacts, "recipe.md");
    for row in ["| Cold prefill · 485K |", "| 485K |", "| 490,000 |"] {
        assert!(md.contains(row), "{row} missing from\n{md}");
    }
    // An older receipt with no target reads the depth from its ID, and a legacy single-length cell from its prompt.
    let mut old = sample();
    {
        let step = old.cells.iter_mut().find(|c| c.kind == CellKind::Prefill).unwrap();
        step.id = "prefill@501k".into();
        step.target_tokens = None;
        step.prompt_tokens_p50 = Some(500_120.0);
    }
    assert!(find(&render::artefacts(&old, &[], &stamp()).unwrap(), "recipe.md").contains("| Cold prefill · 501K |"));
    let legacy = old.cells.iter().find(|c| c.kind == CellKind::Prefill).unwrap().clone();
    assert_eq!(legacy.depth_label().as_deref(), Some("501K"));
    let mut legacy = sample();
    let step = legacy.cells.iter_mut().find(|c| c.kind == CellKind::Prefill).unwrap();
    step.id = "prefill".into();
    step.target_tokens = None;
    assert_eq!(step.depth_label().as_deref(), Some("64K"));
}

#[test]
fn the_mixed_cell_shows_its_long_stream_depth() {
    let mut r = sample();
    r.cells.iter_mut().find(|c| c.kind == CellKind::FloorLong).unwrap().long_prompt_tokens = Some(65_536.0);
    let artefacts = render::artefacts(&r, &[], &stamp()).unwrap();
    assert!(find(&artefacts, "decode.svg").contains("long prompt 65,536 tokens"), "{}", find(&artefacts, "decode.svg"));
    let md = find(&artefacts, "recipe.md");
    assert!(md.contains("| Long prompt tokens |"), "{md}");
    let row = md.lines().find(|l| l.starts_with("| Floor + long context · 8 streams |")).unwrap();
    assert!(row.contains("| 65,536 |"), "{row}");
}

#[test]
fn a_preempted_cell_is_labelled_and_its_number_still_shows() {
    let mut r = sample();
    let bound = r.cells.iter_mut().find(|c| c.id == "floor@c8").unwrap();
    bound.pressure = Some(Pressure { samples: 3, kv_peak_pct: Some(96.0), preemptions: Some(2.0) });
    assert!(bound.capacity_bound());
    let h = render::Headline::of(&r);
    assert!(h.floor_decode_aggregate_bound && h.floor_decode_aggregate.is_some());
    let artefacts = render::artefacts(&r, &[], &stamp()).unwrap();
    let md = find(&artefacts, "recipe.md");
    // The numbers table and the headline row keep the rate, now read as the bound.
    assert!(md.contains("| Floor · 8 streams · capacity-bound |"), "{md}");
    assert!(md.contains("8 agents · fresh prompts, summed · capacity-bound |"), "{md}");
    assert!(find(&artefacts, "decode.svg").contains("Floor · 8 streams · capacity-bound"), "labelled tooltip missing");
    // The card names the level, and card-data's method does too; a cell without pressure claims nothing.
    let card = card::svg(&r);
    assert!(card.contains("Capacity-bound (measured preemptions): floor at 8 streams"), "{card}");
    let data = card_data::data(&r, b"").unwrap().unwrap();
    assert!(data["method"].as_str().unwrap().contains("capacity-bound at 8 agents"), "{data}");
    assert!(!r.cells.iter().find(|c| c.id == "floor@c1").unwrap().capacity_bound());

    // A bound receipt in the README progression prints its value with the label, not as a plain speed result.
    let mut history = sample();
    history.created_utc = "2026-12-01T00:00:00Z".into();
    history.cells.iter_mut().find(|c| c.id == "floor@c8").unwrap().pressure =
        Some(Pressure { samples: 3, kv_peak_pct: Some(96.0), preemptions: Some(2.0) });
    let md = markdown::render(&sample(), &[history]);
    assert!(md.contains("331.7 (8 streams) (capacity-bound)"), "{md}");
}

#[test]
fn the_peak_series_needs_a_ceiling_at_every_floor_level() {
    let mut r = sample();
    let mut c4 = r.cell("ceiling@c8").unwrap().clone();
    (c4.id, c4.concurrency, c4.decode_aggregate_tok_s, c4.decode_tok_s_p50) =
        ("ceiling@c4".into(), 4, Some(400.0), Some(100.0));
    r.cells.push(c4);
    let card = card_data::data(&r, b"").unwrap().unwrap();
    let peak = json!({ "label": "cached code", "sum": [168.9, 400.0, 561.0], "each": [171.2, 100.0, 71.5] });
    assert_eq!(card["conc"]["peak"], peak);
    // A ceiling cell without its rates is not measured: no second bar, no peak.
    r.cells.iter_mut().filter(|c| c.id == "ceiling@c1").for_each(|c| c.decode_tok_s_p50 = None);
    let card = card_data::data(&r, b"").unwrap().unwrap();
    assert_eq!((card["one"]["kinds"].as_array().unwrap().len(), card["conc"].get("peak")), (1, None));
    // No power limits recorded: no power section.
    r.hardware.gpus[0].power_limit_w = None;
    assert_eq!(card_data::data(&r, b"").unwrap().unwrap().get("power"), None);
}

#[test]
fn card_recipe_replaces_only_the_measured_fields_and_keeps_the_rest_in_place() {
    let original = card_recipe();
    let (files, note) =
        card_data::files(&sample(), &fixture_bytes("sample_receipt.json"), Some(original.clone())).unwrap();
    let names: Vec<&str> = files.iter().map(|a| a.file_name.as_str()).collect();
    assert_eq!((names, note), (vec!["card-data.json", "example-recipe.json"], None));
    golden("card-recipe-merged.json", &files[1].bytes);
    let card: Value = serde_json::from_slice(&files[0].bytes).unwrap();
    let merged: Value = serde_json::from_slice(&files[1].bytes).unwrap();
    let keys = |v: &Value| v.as_object().unwrap().keys().cloned().collect::<Vec<_>>();
    // The fixture has every object the card data fills, so no key is added and none moves.
    assert_eq!(keys(&merged), keys(&original));
    let owned: BTreeMap<&str, &[&str]> = card_data::OWNED.into_iter().collect();
    for (key, value) in original.as_object().unwrap() {
        match (key.as_str(), owned.get(key.as_str())) {
            ("source" | "method" | "power", _) => assert_eq!(merged[key], card[key], "{key}"),
            (_, Some(fields)) => {
                for f in *fields {
                    assert_eq!(merged[key].get(f), card[key].get(f), "{key}.{f}");
                }
                // Every other key keeps its value and its place among the kept keys.
                let kept = |v: &Value| -> Vec<(String, Value)> {
                    let map = v.as_object().unwrap();
                    map.iter()
                        .filter(|(k, _)| !fields.contains(&k.as_str()))
                        .map(|(k, v)| (k.clone(), v.clone()))
                        .collect()
                };
                assert_eq!(kept(&merged[key]), kept(value), "{key}");
            }
            _ => assert_eq!(&merged[key], value, "{key}"),
        }
    }
    // The stale peak is gone without moving the key after it; a key the recipe lacked is appended.
    assert_eq!(keys(&merged["conc"]), ["x", "sum", "each", "comment"]);
    assert_eq!(
        keys(&merged["one"]),
        ["agents", "metric", "matchChart", "kinds", "kindsNote", "rate", "ttft", "precision"]
    );
    assert_eq!((merged["power"].get("total"), &merged["provenance"]["sourceRun"]), (None, &json!("kept run")));
    assert_eq!(card_data::invariants(&merged), Vec::<String>::new());
}

#[test]
fn a_card_recipe_that_cannot_be_filled_exits_2_and_writes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let write = |name: &str, v: &Value| {
        let path = dir.path().join(name);
        std::fs::write(&path, serde_json::to_vec_pretty(v).unwrap()).unwrap();
        path.to_str().unwrap().to_string()
    };
    let sample_path = fixtures().join("sample_receipt.json").to_str().unwrap().to_string();
    let recipe = write("recipe.json", &card_recipe());
    let mut no_floor_c1: Value = serde_json::from_slice(&fixture_bytes("sample_receipt.json")).unwrap();
    no_floor_c1["cells"].as_array_mut().unwrap().retain(|c| c["id"] != "floor@c1");
    let no_floor_c1 = write("no-floor-c1.json", &no_floor_c1);
    let mut match_chart = card_recipe();
    match_chart["one"]["matchChart"] = json!(true);
    let mut escape = card_recipe();
    escape["id"] = json!("../escape");
    let sweep = fixtures().join("sweep_receipt.json").to_str().unwrap().to_string();
    let cases = [
        (&sample_path, write("match-chart.json", &match_chart), "the one-agent rate and bars must match the chart"),
        (&no_floor_c1, recipe.clone(), "no floor cell at one stream"),
        (&sample_path, write("escape.json", &escape), "is not a plain file name"),
        (&sweep, recipe.clone(), "card data comes from a qualify receipt, not mode sweep"),
    ];
    for (i, (receipt, recipe, needle)) in cases.iter().enumerate() {
        let out = dir.path().join(format!("out-{i}"));
        let (code, err) =
            sonde_llm(&["render", "--receipt", receipt, "--out", out.to_str().unwrap(), "--card-recipe", recipe]);
        assert_eq!(code, Some(2), "{needle}: {err}");
        assert!(err.contains(needle) && err.contains("--card-recipe"), "{needle}: {err}");
        assert!(!out.exists(), "{needle}: something was written");
    }
    // Without a recipe the same receipt renders everything else and says why it has no card data.
    let out = dir.path().join("plain");
    let (code, err) = sonde_llm(&["render", "--receipt", &no_floor_c1, "--out", out.to_str().unwrap()]);
    assert_eq!(code, Some(0), "{err}");
    assert!(err.contains("card-data.json not written: no floor cell at one stream"), "{err}");
    assert!(!out.join("card-data.json").exists());
    assert!(!std::fs::read_to_string(out.join("recipe.md")).unwrap().contains("### Headline"));
}

#[test]
fn sweep_receipts_get_no_card_data() {
    let r = receipt("sweep_receipt.json");
    let bytes = fixture_bytes("sweep_receipt.json");
    assert_eq!(card_data::data(&r, &bytes), Ok(None));
    assert_eq!(card_data::files(&r, &bytes, None), Ok((Vec::new(), None)));
    assert!(!markdown::render(&r, &[]).contains("### Headline"));
}

#[test]
fn the_card_tiles_and_the_readme_headline_select_the_same_cells() {
    let mut r = sample();
    // A ceiling at every floor level, so the peak series exists.
    let mut c4 = r.cell("ceiling@c8").unwrap().clone();
    (c4.id, c4.concurrency, c4.decode_aggregate_tok_s, c4.decode_tok_s_p50) =
        ("ceiling@c4".into(), 4, Some(400.0), Some(100.0));
    r.cells.push(c4);
    let h = render::Headline::of(&r);
    let n = card_data::Numbers::of(&r).unwrap().unwrap();
    let close = |a: f64, b: f64| (a - b).abs() <= 0.06;
    // Ceiling at one stream: the card's second bar.
    let ceiling = n.one.iter().find(|b| b.label == card_data::CEILING_LABEL).unwrap();
    assert!(close(h.ceiling_decode_c1.unwrap(), ceiling.rate));
    // Floor aggregate: the README's many-agents row.
    let (agents, rate) = h.floor_decode_aggregate.unwrap();
    assert_eq!((agents, close(rate, n.many().sum)), (n.many().agents, true));
    // Ceiling aggregate: the last point of the peak series.
    let (agents, rate) = h.ceiling_decode_aggregate.unwrap();
    let peak = n.peak.as_ref().unwrap().last().unwrap();
    assert_eq!((agents, close(rate, peak.sum)), (peak.agents, true));
    // A ramp step on a cached prefix is an append prefill, never the cold-prefill tile.
    assert_eq!(h.cold_prefill, Some(9090.2));
    let mut ramp = sample();
    let mut step = ramp.cells.iter().find(|c| c.kind == CellKind::Prefill).unwrap().clone();
    (step.id, step.cached_tokens_p50, step.prefill_tok_s) = ("prefill@128k".into(), Some(65_536.0), Some(99_999.0));
    ramp.cells.push(step);
    assert_eq!(render::Headline::of(&ramp).cold_prefill, Some(9090.2));
}
