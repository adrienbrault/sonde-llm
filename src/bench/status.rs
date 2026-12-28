//! `--status-file`: a compact JSON snapshot rewritten after each shape or in-boot pair.
//!
//! The file is replaced by writing a temporary file in the same directory and renaming it over the destination, so a
//! reader sees the previous snapshot or the next one and never a partial write.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::Serialize;

/// One progress snapshot. `last_metric` is the last shape's stall-free step time (ms) when `measure` has one, or a
/// bench cell's primary throughput metric (prefill or decode tok/s).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Snapshot {
    pub phase: String,
    pub completed: usize,
    pub total: usize,
    pub current_shape: String,
    pub elapsed_s: f64,
    pub eta_s: f64,
    pub last_metric: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_metric: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_pct: Option<f64>,
}

/// Where to publish [`Snapshot`]s, and when the run started (elapsed and ETA are measured from here).
#[derive(Debug, Clone)]
pub struct Progress {
    path: Option<PathBuf>,
    started: Instant,
    phase: String,
    baseline: BTreeMap<String, f64>,
}

impl Progress {
    pub fn new(path: Option<PathBuf>, phase: impl Into<String>) -> Self {
        Progress { path, started: Instant::now(), phase: phase.into(), baseline: BTreeMap::new() }
    }

    pub fn with_baseline(path: Option<PathBuf>, phase: impl Into<String>, baseline: BTreeMap<String, f64>) -> Self {
        Progress { path, started: Instant::now(), phase: phase.into(), baseline }
    }

    pub fn tick(&self, completed: usize, total: usize, current_shape: &str, last_metric: Option<f64>) {
        use std::io::Write as _;
        let elapsed = self.started.elapsed().as_secs_f64();
        let eta =
            if completed == 0 { 0.0 } else { elapsed * (total.saturating_sub(completed) as f64) / completed as f64 };
        let baseline_metric = self.baseline.get(current_shape).copied().filter(|b| b.is_finite() && *b > 0.0);
        let delta_pct = match (last_metric, baseline_metric) {
            (Some(m), Some(b)) if m.is_finite() => Some(crate::http::round3(((m - b) / b) * 100.0)),
            _ => None,
        };
        // Line-buffered progress on stderr (ignores EPIPE when stderr is closed).
        if matches!(self.phase.as_str(), "screen" | "bench") {
            let metric = match (last_metric, delta_pct) {
                (Some(m), Some(d)) => format!("  metric={m:.1} ({d:+.1}% vs base)"),
                (Some(m), None) => format!("  metric={m:.1}"),
                (None, _) => String::new(),
            };
            let _ = writeln!(
                std::io::stderr(),
                "[{} {completed}/{total}] {current_shape}{metric}  elapsed={elapsed:.1}s  eta={eta:.0}s",
                self.phase
            );
            let _ = std::io::stderr().flush();
        }
        let Some(path) = &self.path else { return };
        let snap = Snapshot {
            phase: self.phase.clone(),
            completed,
            total,
            current_shape: current_shape.to_string(),
            elapsed_s: crate::http::round3(elapsed),
            eta_s: crate::http::round3(eta),
            last_metric,
            baseline_metric,
            delta_pct,
        };
        if let Err(e) = write_snapshot(path, &snap) {
            let _ = writeln!(std::io::stderr(), "warning: --status-file {}: {e}", path.display());
        }
    }
}

/// Atomically replace `path` with `snap` as one JSON object (temp file in the same directory, then rename).
pub fn write_snapshot(path: &Path, snap: &Snapshot) -> std::io::Result<()> {
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => PathBuf::from("."),
    };
    std::fs::create_dir_all(&parent)?;
    let mut tmp_name = std::ffi::OsString::from(".");
    tmp_name.push(path.file_name().unwrap_or_default());
    tmp_name.push(format!(".{}.{}.tmp", std::process::id(), crate::workload::nonce()));
    let tmp = parent.join(tmp_name);
    let mut text = serde_json::to_vec(snap).map_err(std::io::Error::other)?;
    text.push(b'\n');
    if let Err(e) = std::fs::write(&tmp, &text) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_file_updates_are_atomic_json() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("status.json");
        let started = Instant::now();
        let snap = |completed: usize| Snapshot {
            phase: "measure".into(),
            completed,
            total: 4,
            current_shape: "decode@c2".into(),
            elapsed_s: crate::http::round3(started.elapsed().as_secs_f64()),
            eta_s: 1.5,
            last_metric: Some(10.5),
            baseline_metric: None,
            delta_pct: None,
        };
        write_snapshot(&path, &snap(1)).unwrap();
        let first: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(first["phase"], "measure");
        assert_eq!(first["completed"], 1);
        assert_eq!(first["total"], 4);
        assert_eq!(first["current_shape"], "decode@c2");
        assert!(first["elapsed_s"].as_f64().unwrap() >= 0.0);
        assert_eq!(first["eta_s"], 1.5);
        assert_eq!(first["last_metric"], serde_json::json!(10.5));
        assert!(first.get("baseline_metric").is_none());
        assert!(first.get("delta_pct").is_none());
        write_snapshot(&path, &snap(2)).unwrap();
        let second: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(second["completed"], 2);
        assert_eq!(second["last_metric"], serde_json::json!(10.5));
        let names: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, ["status.json"], "a temp file must not remain after the rename: {names:?}");
        let progress = Progress::new(Some(path.clone()), "inboot");
        progress.tick(1, 2, "decode@c1", None);
        let third: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(third["phase"], "inboot");
        assert_eq!(third["completed"], 1);
        assert_eq!(third["total"], 2);
        assert_eq!(third["current_shape"], "decode@c1");
        assert!(third["last_metric"].is_null());
        assert!(third["eta_s"].as_f64().unwrap() >= 0.0);

        let mut base = BTreeMap::new();
        base.insert("floor@c4".into(), 100.0);
        let with_base = Progress::with_baseline(Some(path.clone()), "bench", base);
        with_base.tick(1, 4, "floor@c4", Some(96.5));
        let fourth: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(fourth["baseline_metric"], serde_json::json!(100.0));
        assert_eq!(fourth["delta_pct"], serde_json::json!(-3.5));
    }
}
