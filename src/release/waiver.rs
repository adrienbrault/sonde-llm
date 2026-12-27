//! Scoped waivers: a human accepts one FAIL row of one receipt, named by the sha256 of the receipt file, for a stated
//! reason. The receipt keeps its FAIL. Promote and publish record each waiver they use in a sidecar beside the receipt
//! (`<stem>.waivers.json`), where `history` and the card find it later; a reader applies an entry only while the
//! receipt's bytes still hash to its sha256 and the row is still a FAIL there.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::bench::receipt::Receipt;
use crate::schema::Status;

pub const WAIVERS_SCHEMA: &str = "sonde-llm/waivers/v1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Waiver {
    /// Hex sha256 of the receipt file whose row is waived.
    pub receipt_sha256: String,
    /// The waived gate row, `layer/id`.
    pub check: String,
    pub reason: String,
    /// When it was first used, RFC 3339 UTC.
    pub waived_utc: String,
    /// The command that used it (`release promote`, `release publish`).
    pub command: String,
}

impl Waiver {
    /// `<check> FAIL, waived: <reason>`, as history, the card and recipe.md show it.
    pub fn label(&self) -> String {
        format!("{} FAIL, waived: {}", self.check, self.reason)
    }
}

/// The waived rows, `layer/id`.
pub fn checks(waivers: &[Waiver]) -> Vec<String> {
    waivers.iter().map(|w| w.check.clone()).collect()
}

/// The sidecar: every waiver recorded for the receipt beside it, oldest first.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WaiverFile {
    pub schema: String,
    pub waivers: Vec<Waiver>,
}

/// One `--waive <sha256>:<check>` with its `--reason`.
#[derive(Debug, Clone, PartialEq)]
pub struct Request {
    pub sha256: String,
    pub check: String,
    pub reason: String,
}

/// Pairs `--waive` specs with `--reason` texts in the order given; Err names a malformed spec or a waiver without a
/// reason.
pub fn requests(specs: &[String], reasons: &[String]) -> Result<Vec<Request>, String> {
    if reasons.len() > specs.len() {
        return Err(format!(
            "{} --reason given for {} --waive: each reason goes with one waiver",
            reasons.len(),
            specs.len()
        ));
    }
    specs
        .iter()
        .enumerate()
        .map(|(i, spec)| {
            let (sha, check) = spec
                .split_once(':')
                .filter(|(sha, check)| is_hex_sha256(sha) && !check.trim().is_empty())
                .ok_or_else(|| format!("--waive {spec:?} is not <64 hex digits of the receipt's sha256>:<check id>"))?;
            let reason = reasons.get(i).map(|r| r.trim()).filter(|r| !r.is_empty());
            let reason =
                reason.ok_or_else(|| format!("--waive {spec} has no --reason: say why the FAIL is accepted"))?;
            Ok(Request { sha256: sha.to_ascii_lowercase(), check: check.trim().to_string(), reason: reason.into() })
        })
        .collect()
}

fn is_hex_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// The distinct `layer/id` of the rows `check` names (`layer/id` exactly, or a bare id in any layer), with the worst
/// status each has in the receipt's gate reports.
fn named_rows(r: &Receipt, check: &str) -> Vec<(String, Status)> {
    let mut out: Vec<(String, Status)> = Vec::new();
    for row in r.gates.iter().flat_map(|g| &g.rows) {
        let full = format!("{}/{}", row.layer, row.id);
        if row.id != check && full != check {
            continue;
        }
        match out.iter_mut().find(|(c, _)| *c == full) {
            Some((_, s)) => *s = (*s).max(row.status),
            None => out.push((full, row.status)),
        }
    }
    out
}

/// The waivers `requests` make for the receipt whose file hashes to `receipt_sha256`; Err names the first that matches
/// no given receipt, names no FAIL row of it, is ambiguous, or repeats a row.
pub fn resolve(
    r: &Receipt,
    receipt_sha256: &str,
    requests: &[Request],
    command: &str,
    now_utc: &str,
) -> Result<Vec<Waiver>, String> {
    let mut out: Vec<Waiver> = Vec::new();
    for q in requests {
        let spec = format!("{}:{}", q.sha256, q.check);
        if q.sha256 != receipt_sha256 {
            return Err(format!(
                "--waive {spec}: no given receipt has that sha256 (the receipt's is {receipt_sha256})"
            ));
        }
        let rows = named_rows(r, &q.check);
        let failing: Vec<&String> = rows.iter().filter(|(_, s)| *s == Status::Fail).map(|(c, _)| c).collect();
        let check = match (failing.as_slice(), rows.as_slice()) {
            ([one], _) => (*one).clone(),
            ([], []) => return Err(format!("--waive {spec}: the receipt records no gate row {}", q.check)),
            ([], seen) => {
                let seen: Vec<String> = seen.iter().map(|(c, s)| format!("{c} as {s}")).collect();
                return Err(format!(
                    "--waive {spec}: the receipt records {}, not FAIL: nothing to waive",
                    seen.join(", ")
                ));
            }
            (many, _) => {
                let many: Vec<&str> = many.iter().map(|c| c.as_str()).collect();
                return Err(format!(
                    "--waive {spec}: names FAIL rows in several layers ({}); give one as layer/id",
                    many.join(", ")
                ));
            }
        };
        if out.iter().any(|w| w.check == check) {
            return Err(format!("--waive {spec}: {check} is waived twice"));
        }
        // A waiver lets exactly one row through; rows of one id in one report cannot be told apart.
        if let Some(g) = r.gates.iter().find(|g| {
            let fails = g.rows.iter().filter(|r| r.status == Status::Fail && format!("{}/{}", r.layer, r.id) == check);
            fails.count() > 1
        }) {
            return Err(format!(
                "--waive {spec}: the {} report holds several FAIL rows {check}; a waiver covers exactly one",
                g.command
            ));
        }
        out.push(Waiver {
            receipt_sha256: receipt_sha256.into(),
            check,
            reason: q.reason.clone(),
            waived_utc: now_utc.into(),
            command: command.into(),
        });
    }
    Ok(out)
}

/// `<receipt stem>.waivers.json` beside the receipt.
pub fn sidecar_path(receipt: &Path) -> PathBuf {
    let stem = receipt.file_stem().map_or_else(|| "receipt".into(), |s| s.to_string_lossy().into_owned());
    receipt.with_file_name(format!("{stem}.waivers.json"))
}

fn read(path: &Path) -> Result<Option<WaiverFile>, String> {
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    let f: WaiverFile = serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    if f.schema != WAIVERS_SCHEMA {
        return Err(format!("{}: schema {:?}, not {WAIVERS_SCHEMA:?}", path.display(), f.schema));
    }
    Ok(Some(f))
}

/// The waivers recorded beside `receipt_path` that apply to `r` as it is: its file's sha256 and a row it still records
/// as FAIL; the earliest entry per row. No sidecar is no waiver; an unreadable one is an error.
pub fn applying(receipt_path: &Path, r: &Receipt, receipt_sha256: &str) -> Result<Vec<Waiver>, String> {
    applying_file(&sidecar_path(receipt_path), r, receipt_sha256)
}

/// Same as [`applying`], reading an explicit waivers file path instead of the receipt's sidecar.
pub fn applying_file(path: &Path, r: &Receipt, receipt_sha256: &str) -> Result<Vec<Waiver>, String> {
    let Some(f) = read(path)? else {
        return Ok(Vec::new());
    };
    let mut out: Vec<Waiver> = Vec::new();
    for w in f.waivers {
        let failing = named_rows(r, &w.check).iter().any(|(c, s)| *c == w.check && *s == Status::Fail);
        if w.receipt_sha256 == receipt_sha256 && failing && !out.iter().any(|o| o.check == w.check) {
            out.push(w);
        }
    }
    Ok(out)
}

/// Appends `new` to the sidecar beside `receipt_path`, written whole (temp file and rename); an entry with the same
/// receipt, row and reason is not repeated. Err leaves the sidecar as it was.
pub fn record(receipt_path: &Path, new: &[Waiver]) -> anyhow::Result<PathBuf> {
    let path = sidecar_path(receipt_path);
    let mut f = read(&path)
        .map_err(anyhow::Error::msg)?
        .unwrap_or(WaiverFile { schema: WAIVERS_SCHEMA.into(), waivers: Vec::new() });
    for w in new {
        let known = f
            .waivers
            .iter()
            .any(|o| (&o.receipt_sha256, &o.check, &o.reason) == (&w.receipt_sha256, &w.check, &w.reason));
        if !known {
            f.waivers.push(w.clone());
        }
    }
    crate::release::promote::write_pin_bytes(&path, (serde_json::to_string_pretty(&f)? + "\n").as_bytes())?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sample receipt with its gate failing on `live/chat-canberra` and, with `second`, on `cliff/telemetry`.
    fn failing(second: bool) -> Receipt {
        let mut r: Receipt = serde_json::from_str(include_str!("../../tests/fixtures/sample_receipt.json")).unwrap();
        let g = &mut r.gates[0];
        g.status = Status::Fail;
        g.counts.fail = 1 + usize::from(second);
        let row = crate::bench::receipt::RowSummary {
            layer: "live".into(),
            id: "chat-canberra".into(),
            need: "N12".into(),
            status: Status::Fail,
        };
        g.rows.push(row);
        if second {
            g.rows.iter_mut().find(|r| r.id == "telemetry").unwrap().status = Status::Fail;
        }
        r
    }

    fn sha() -> String {
        "ab".repeat(32)
    }

    fn request(check: &str) -> Request {
        Request { sha256: sha(), check: check.into(), reason: "accepted".into() }
    }

    #[test]
    fn specs_pair_with_their_reasons_in_order() {
        let specs = [format!("{}:chat-canberra", "AB".repeat(32)), format!("{}:live/x", sha())];
        let got = requests(&specs, &["one".into(), " two ".into()]).unwrap();
        assert_eq!(
            (got[0].sha256.as_str(), got[0].check.as_str(), got[0].reason.as_str()),
            (sha().as_str(), "chat-canberra", "one")
        );
        assert_eq!((got[1].check.as_str(), got[1].reason.as_str()), ("live/x", "two"));
        assert!(requests(&specs, &["one".into()]).unwrap_err().contains("has no --reason"));
        assert!(requests(&specs[..1], &[" ".into()]).unwrap_err().contains("has no --reason"));
        assert!(requests(&specs[..1], &["a".into(), "b".into()]).is_err());
        assert!(requests(&["abc:chat-canberra".into()], &["a".into()]).unwrap_err().contains("is not <64 hex"));
        assert!(requests(&[format!("{}:", sha())], &["a".into()]).is_err());
    }

    #[test]
    fn a_waiver_names_exactly_one_failing_row_of_that_receipt() {
        let r = failing(false);
        let w = resolve(&r, &sha(), &[request("chat-canberra")], "release promote", "t").unwrap();
        assert_eq!((w[0].check.as_str(), w[0].command.as_str()), ("live/chat-canberra", "release promote"));
        let err = |q: Request| resolve(&r, &sha(), &[q], "c", "t").unwrap_err();
        let mut other = request("chat-canberra");
        other.sha256 = "cd".repeat(32);
        assert!(err(other).contains("no given receipt has that sha256"));
        assert!(err(request("reasoning-history")).contains("live/reasoning-history as PASS, not FAIL"));
        assert!(err(request("cliff/chat-canberra")).contains("records no gate row cliff/chat-canberra"));
        let twice = resolve(&r, &sha(), &[request("chat-canberra"), request("live/chat-canberra")], "c", "t");
        assert!(twice.unwrap_err().contains("waived twice"));
        // A bare id failing in two layers is ambiguous.
        let mut r2 = failing(false);
        r2.gates[0].rows.push(crate::bench::receipt::RowSummary {
            layer: "cliff".into(),
            id: "chat-canberra".into(),
            need: "N12".into(),
            status: Status::Fail,
        });
        assert!(resolve(&r2, &sha(), &[request("chat-canberra")], "c", "t").unwrap_err().contains("several layers"));
        // Two FAIL rows of one check in one report: neither can be waived alone.
        let mut r3 = failing(false);
        let again = r3.gates[0].rows.last().unwrap().clone();
        r3.gates[0].rows.push(again);
        r3.gates[0].counts.fail = 2;
        assert!(resolve(&r3, &sha(), &[request("chat-canberra")], "c", "t").unwrap_err().contains("several FAIL rows"));
        assert_eq!(
            r3.unpublishable_waiving(&["live/chat-canberra".into()]).len(),
            1,
            "a hand-written sidecar cannot either"
        );
    }

    #[test]
    fn only_the_waived_row_leaves_the_reasons() {
        let one = failing(false);
        assert_eq!(one.unpublishable(), ["the gate report is FAIL"], "the receipt itself is unchanged");
        assert!(one.unpublishable_waiving(&["live/chat-canberra".into()]).is_empty());
        let two = failing(true);
        assert_eq!(
            two.unpublishable_waiving(&["live/chat-canberra".into()]),
            ["the gate report is FAIL beyond the waived live/chat-canberra"]
        );
        // A failure counted without a row behind it still stands.
        let mut hidden = failing(false);
        hidden.gates[0].counts.fail = 2;
        assert_eq!(hidden.unpublishable_waiving(&["live/chat-canberra".into()]).len(), 1);
        // Judged by the rows, not the counts: a second FAIL row that the counts do not hold still stands.
        let mut undercounted = failing(true);
        undercounted.gates[0].counts.fail = 1;
        assert_eq!(undercounted.gates[0].status_waiving(&["live/chat-canberra".into()]), Status::Fail);
        assert_eq!(undercounted.unpublishable_waiving(&["live/chat-canberra".into()]).len(), 1);
        // A WARN row the counts do not hold leaves it WARN, not PASS.
        let mut warn = failing(false);
        warn.gates[0].rows[0].status = Status::Warn;
        assert_eq!(warn.gates[0].status_waiving(&["live/chat-canberra".into()]), Status::Warn);
    }

    #[test]
    fn the_sidecar_keeps_every_decision_and_applies_only_to_the_same_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let receipt = dir.path().join("qualify.json");
        assert_eq!(sidecar_path(&receipt), dir.path().join("qualify.waivers.json"));
        let r = failing(false);
        let w = resolve(&r, &sha(), &[request("chat-canberra")], "release promote", "t1").unwrap();
        record(&receipt, &w).unwrap();
        record(&receipt, &w).unwrap();
        let mut stale = w[0].clone();
        stale.receipt_sha256 = "cd".repeat(32);
        record(&receipt, &[stale]).unwrap();
        let file: WaiverFile = serde_json::from_slice(&std::fs::read(sidecar_path(&receipt)).unwrap()).unwrap();
        assert_eq!(file.waivers.len(), 2, "the same decision is not repeated");
        assert_eq!(applying(&receipt, &r, &sha()).unwrap(), w);
        assert!(applying(&receipt, &r, &"ef".repeat(32)).unwrap().is_empty(), "another receipt's bytes");
        assert!(applying(&receipt, &failing(false), &sha()).is_ok());
        let mut passing = failing(false);
        passing.gates[0].rows.last_mut().unwrap().status = Status::Pass;
        assert!(applying(&receipt, &passing, &sha()).unwrap().is_empty(), "the row is no longer a FAIL");
        std::fs::write(sidecar_path(&receipt), "{").unwrap();
        assert!(applying(&receipt, &r, &sha()).is_err());
        assert!(record(&receipt, &w).is_err(), "a broken sidecar is never overwritten");
        assert!(applying(&dir.path().join("other.json"), &r, &sha()).unwrap().is_empty());
    }
}
