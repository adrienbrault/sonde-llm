//! `RUN/journal.jsonl`: one JSON record per line, appended with `O_APPEND`, one write and an fsync each, `seq`
//! gapless from the header's 0. An intent record is durable before its side effect. Private: it keeps adapter free
//! text (holder names, failure details) that no shareable file may carry.

use std::fs::{File, OpenOptions, TryLockError};
use std::io::Write as _;
use std::path::Path;

use serde_json::{Map, Value, json};

use crate::bench::score::sha256_bytes;

pub const JOURNAL_SCHEMA: &str = "sonde-llm/experiment-journal/v1";

pub struct Journal {
    file: File,
    pub records: Vec<Value>,
    /// The file's length through the last whole record: a failed append is cut back to it.
    len: u64,
    /// A failed append could not be cut back: nothing more is written, so the file stays readable.
    stopped: bool,
}

/// The complete records and the torn tail after the last newline. A bad line before it, a record without a kind or
/// a `seq` gap refuses: only the tail can be a write cut short.
pub fn parse(bytes: &[u8]) -> Result<(Vec<Value>, &[u8]), String> {
    let end = bytes.iter().rposition(|b| *b == b'\n').map_or(0, |i| i + 1);
    let (body, tail) = bytes.split_at(end);
    let mut out = Vec::new();
    for (n, line) in body.strip_suffix(b"\n").into_iter().flat_map(|b| b.split(|c| *c == b'\n')).enumerate() {
        let v: Value = serde_json::from_slice(line).map_err(|e| format!("journal line {}: {e}", n + 1))?;
        if v["seq"].as_u64() != Some(n as u64) || !v["kind"].is_string() {
            return Err(format!("journal line {}: not record seq {n} with a kind (a gap or a foreign line)", n + 1));
        }
        if n == 0 && (v["kind"] != "header" || v["schema"] != JOURNAL_SCHEMA) {
            return Err(format!("journal line 1: not a {JOURNAL_SCHEMA} header"));
        }
        out.push(v);
    }
    Ok((out, tail))
}

impl Journal {
    /// The runner's open: refuses a bad journal untouched, else truncates a torn tail to the last newline (synced)
    /// and journals what it dropped.
    pub fn open(path: &Path) -> Result<Journal, String> {
        let io = |e: std::io::Error| format!("{}: {e}", path.display());
        let file = OpenOptions::new().read(true).append(true).open(path).map_err(io)?;
        let bytes = std::fs::read(path).map_err(io)?;
        let (records, tail) = parse(&bytes)?;
        if records.is_empty() {
            return Err(format!("{}: no complete header; remove the run directory to start over", path.display()));
        }
        let dropped = (!tail.is_empty()).then(|| (tail.len(), sha256_bytes(tail)));
        let len = (bytes.len() - tail.len()) as u64;
        if dropped.is_some() {
            file.set_len(len).and_then(|()| file.sync_all()).map_err(io)?;
        }
        let mut j = Journal { file, records, len, stopped: false };
        if let Some((bytes, sha256)) = dropped {
            j.append("torn_tail_dropped", json!({"bytes": bytes, "sha256": sha256})).map_err(io)?;
        }
        Ok(j)
    }

    /// A new journal whose first record is the header.
    pub fn create(path: &Path, header: Value) -> Result<Journal, String> {
        let file = OpenOptions::new().read(true).append(true).create_new(true).open(path);
        let file = file.map_err(|e| format!("{}: {e}", path.display()))?;
        let mut j = Journal { file, records: Vec::new(), len: 0, stopped: false };
        j.append("header", header).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(j)
    }

    pub fn header(&self) -> &Value {
        &self.records[0]
    }

    /// Appends one record (`seq`, `unix_s`, `kind`, then the fields) in one write, then fsyncs; returns its seq.
    pub fn append(&mut self, kind: &str, fields: Value) -> std::io::Result<u64> {
        self.append_with(kind, fields, |f, line| f.write_all(line).and_then(|()| f.sync_all()))
    }

    /// [`Journal::append`] through `write`. On any error the file is cut back to its last whole record, so a later
    /// record keeps the seq gapless and the file parseable; if even that fails, nothing more is written.
    fn append_with(
        &mut self,
        kind: &str,
        fields: Value,
        write: impl FnOnce(&mut File, &[u8]) -> std::io::Result<()>,
    ) -> std::io::Result<u64> {
        if self.stopped {
            return Err(std::io::Error::other("an earlier failed append could not be cut back"));
        }
        let seq = self.records.len() as u64;
        let mut m = Map::new();
        m.insert("seq".into(), seq.into());
        m.insert("unix_s".into(), json!(crate::http::round3(unix_now())));
        m.insert("kind".into(), kind.into());
        if let Some(obj) = fields.as_object() {
            for (k, v) in obj {
                if !matches!(k.as_str(), "seq" | "unix_s" | "kind") {
                    m.insert(k.clone(), v.clone());
                }
            }
        }
        let rec = Value::Object(m);
        let mut line = serde_json::to_vec(&rec)?;
        line.push(b'\n');
        if let Err(e) = write(&mut self.file, &line) {
            self.stopped = self.file.set_len(self.len).and_then(|()| self.file.sync_all()).is_err();
            return Err(e);
        }
        self.len += line.len() as u64;
        self.records.push(rec);
        Ok(seq)
    }
}

pub fn unix_now() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

/// `RUN/run.lock`, held exclusively for the whole run. One retry, so a `status` probe never makes a runner refuse.
pub fn lock(dir: &Path) -> Result<File, String> {
    let path = dir.join("run.lock");
    let f = OpenOptions::new().create(true).truncate(false).write(true).open(&path);
    let f = f.map_err(|e| format!("{}: {e}", path.display()))?;
    for last in [false, true] {
        match f.try_lock() {
            Ok(()) => return Ok(f),
            Err(TryLockError::WouldBlock) if !last => std::thread::sleep(std::time::Duration::from_millis(250)),
            Err(TryLockError::WouldBlock) => break,
            Err(TryLockError::Error(e)) => return Err(format!("{}: {e}", path.display())),
        }
    }
    Err(format!("{}: another runner holds this run", path.display()))
}

/// Whether a runner holds the run now: a shared probe that creates nothing and releases at once.
pub fn runner_live(dir: &Path) -> bool {
    File::open(dir.join("run.lock")).is_ok_and(|f| f.try_lock_shared().is_err())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum State {
    Open,
    Booting(String),
    Serving(String),
    /// A block started on the arm and not yet measured or set aside.
    Measuring(String, u64),
    Restoring,
    Closed(String),
    Outstanding(String),
}

impl State {
    pub fn label(&self) -> String {
        match self {
            State::Open => "open".into(),
            State::Booting(a) => format!("booting({a})"),
            State::Serving(a) => format!("serving({a})"),
            State::Measuring(a, k) => format!("measuring({a}, b{k})"),
            State::Restoring => "restoring".into(),
            State::Closed(o) => format!("closed({o})"),
            State::Outstanding(r) => format!("outstanding({r})"),
        }
    }
}

/// One attempt: one lease, from `attempt_opened` to closed or outstanding.
#[derive(Debug, Clone)]
pub struct Attempt {
    pub n: u64,
    pub lease: String,
    pub state: State,
    /// The seq of its last record.
    pub seq: u64,
    /// Its first failure's phase and kind (write-once).
    pub failure: Option<(String, String)>,
}

/// The attempts, folded from the records in order; a record naming an attempt never opened refuses.
pub fn attempts(records: &[Value]) -> Result<Vec<Attempt>, String> {
    let mut out: Vec<Attempt> = Vec::new();
    for r in records {
        let Some(n) = r["attempt"].as_u64() else { continue };
        let (kind, seq, s) = (r["kind"].as_str().unwrap_or(""), r["seq"].as_u64().unwrap_or(0), |k: &str| {
            r[k].as_str().unwrap_or("").to_string()
        });
        if kind == "attempt_opened" {
            if out.iter().any(|a| a.n == n) {
                return Err(format!("journal seq {seq}: attempt {n} was already opened"));
            }
            out.push(Attempt { n, lease: s("lease"), state: State::Open, seq, failure: None });
            continue;
        }
        let a = out.iter_mut().find(|a| a.n == n).ok_or(format!("journal seq {seq}: attempt {n} was never opened"))?;
        a.seq = seq;
        match kind {
            "boot_started" if r["dry_run"] != true => a.state = State::Booting(s("arm")),
            "arm_ready" => a.state = State::Serving(s("arm")),
            "block_started" => a.state = State::Measuring(s("arm"), r["block"].as_u64().unwrap_or(0)),
            // Only a block in flight returns the attempt to serving: a reconcile record never reopens a closed one.
            "block_measured" | "block_set_aside" if matches!(a.state, State::Measuring(..)) => {
                a.state = State::Serving(s("arm"))
            }
            "failure" if a.failure.is_none() => a.failure = Some((s("phase"), s("failure"))),
            "restore_started" => a.state = State::Restoring,
            "attempt_closed" => a.state = State::Closed(s("outcome")),
            "attempt_outstanding" => a.state = State::Outstanding(s("reason")),
            _ => {}
        }
    }
    Ok(out)
}

/// The attempt's last `arm_ready`: the arm it serves, on which boot, image, argv and model.
pub fn ready<'a>(records: &'a [Value], attempt: u64, arm: Option<&str>) -> Option<&'a Value> {
    let mine = |r: &&Value| r["attempt"] == attempt && arm.is_none_or(|a| r["arm"] == a);
    records.iter().rev().filter(|r| r["kind"] == "arm_ready").find(mine)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_failed_append_is_cut_back_and_the_next_record_parses() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("journal.jsonl");
        let mut j = Journal::create(&path, json!({"schema": JOURNAL_SCHEMA})).unwrap();
        let fail = |e: &str| Err(std::io::Error::other(e.to_string()));
        // Half a line lands before ENOSPC; then a whole line lands and its fsync fails.
        let half = |f: &mut File, l: &[u8]| f.write_all(&l[..l.len() / 2]).and_then(|()| fail("no space"));
        assert!(j.append_with("boot_started", json!({}), half).is_err());
        let unsynced = |f: &mut File, l: &[u8]| f.write_all(l).and_then(|()| fail("fsync"));
        assert!(j.append_with("boot_started", json!({}), unsynced).is_err());
        j.append("boot_finished", json!({})).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let (records, tail) = parse(&bytes).unwrap();
        assert_eq!((records.len(), tail.len(), &records[1]["kind"]), (2, 0, &json!("boot_finished")));
    }
}
