//! Cache pressure per qualify cell. A cell's throughput moves with what the server did beside the requests: a KV cache
//! filled to the brim preempts a request and recomputes it inside the cell's time at the same step times, so the
//! number reads as a slower build. Around each cell's timed part, the server's Prometheus metrics (found and filtered
//! as cliff's telemetry reads them) are scraped just before, every half second on a task of its own, and just after.
//! The cell records the highest KV-cache usage the in-cell scrapes read, and the preemption counter's growth from the
//! scrape just before to the one just after.

use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use tokio::task::JoinHandle;
use tokio_util::sync::{CancellationToken, DropGuard};

use super::receipt::Pressure;
use crate::check::Ctx;
use crate::cliff::telemetry::{self, Samples};

/// Between the starts of two scrapes while a cell runs: one GET, beside requests that last seconds.
const EVERY: Duration = Duration::from_millis(500);
/// A scrape slower than this is dropped, so a stuck metrics endpoint never holds a cell up.
const SCRAPE_TIMEOUT: Duration = Duration::from_secs(2);

/// The run's view of the metrics endpoint: whether it ever answered, and which missing series were noted, so each
/// absence is said once per receipt.
#[derive(Default)]
pub(crate) struct Watch(Mutex<State>);

#[derive(Default)]
struct State {
    off: bool,
    answered: bool,
    no_kv: bool,
    no_counter: bool,
}

/// What one scrape read: the KV-cache usage (a fraction), the preemption counter, and the serving process's start
/// time, each None when not exported.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Reading {
    kv: Option<f64>,
    counter: Option<f64>,
    boot: Option<f64>,
}

impl Reading {
    fn of(s: &Samples) -> Self {
        Reading {
            kv: telemetry::kv_usage(s),
            counter: telemetry::preemption_count(s),
            boot: telemetry::process_start(s),
        }
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

async fn scrape(ctx: &Ctx) -> Result<Reading, String> {
    match tokio::time::timeout(SCRAPE_TIMEOUT, telemetry::scrape(ctx)).await {
        Ok(read) => read.map(|s| Reading::of(&s)),
        Err(_) => Err(format!("no answer within {} s", SCRAPE_TIMEOUT.as_secs())),
    }
}

/// One cell's sampling; [`Watching::stop`] ends it and gives the cell's [`Pressure`]. Dropped without `stop` (a cell
/// cut short), it ends the sampling task.
pub(crate) struct Watching(Option<Active>);

struct Active {
    /// The scrape just before the cell.
    start: Result<Reading, String>,
    /// Whether a missing counter around this cell is news (not already noted for the run).
    expect_counter: bool,
    stop: CancellationToken,
    _cancel_on_drop: DropGuard,
    task: JoinHandle<()>,
    during: Arc<Mutex<Vec<Reading>>>,
}

impl Watch {
    /// A watch that never scrapes (`bench --no-telemetry`).
    pub(crate) fn off() -> Self {
        Watch(Mutex::new(State { off: true, ..Default::default() }))
    }

    /// Scrapes once, then every [`EVERY`] on a task of its own until [`Watching::stop`]. No endpoint, or one exporting
    /// neither series, is noted once and turns sampling off for the run; one missing series is noted once.
    pub(crate) async fn start(&self, ctx: &Ctx, notes: &mut Vec<String>) -> Watching {
        if lock(&self.0).off || ctx.client.deadline.left().is_err() {
            return Watching(None);
        }
        let start = scrape(ctx).await;
        let mut st = lock(&self.0);
        let url = || telemetry::metrics_url(ctx);
        match &start {
            Err(e) if !st.answered => {
                st.off = true;
                notes.push(format!(
                    "cell pressure: no Prometheus metrics at {} ({e}): cells carry no KV-cache peak or preemption count",
                    url()
                ));
                return Watching(None);
            }
            // A later scrape that fails leaves this cell's counter growth unknown (noted at stop), not the run's
            // sampling off.
            Err(_) => {}
            Ok(r) => {
                st.answered = true;
                let (kv, counter) = (r.kv.is_some(), r.counter.is_some());
                if !kv && !counter {
                    st.off = true;
                    notes.push(format!(
                        "cell pressure: the metrics at {} export no KV-cache usage gauge and no preemption counter: \
                         cells carry neither",
                        url()
                    ));
                    return Watching(None);
                }
                if !kv && !st.no_kv {
                    st.no_kv = true;
                    notes.push(format!("cell pressure: the metrics at {} export no KV-cache usage gauge", url()));
                }
                if !counter && !st.no_counter {
                    st.no_counter = true;
                    notes.push(format!("cell pressure: the metrics at {} export no preemption counter", url()));
                }
            }
        }
        let expect_counter = !st.no_counter;
        drop(st);
        let during = Arc::new(Mutex::new(Vec::new()));
        let stop = CancellationToken::new();
        let task = {
            let (ctx, stop, during) = (ctx.clone(), stop.clone(), during.clone());
            tokio::spawn(async move {
                let mut tick = tokio::time::interval(EVERY.mul_f64(crate::cliff::time_scale()));
                tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
                tick.tick().await;
                loop {
                    let read = tokio::select! {
                        biased;
                        _ = stop.cancelled() => break,
                        _ = tick.tick() => tokio::select! {
                            biased;
                            _ = stop.cancelled() => break,
                            read = scrape(&ctx) => read,
                        },
                    };
                    if let Ok(r) = read {
                        lock(&during).push(r);
                    }
                }
            })
        };
        let guard = stop.clone().drop_guard();
        Watching(Some(Active { start, expect_counter, stop, _cancel_on_drop: guard, task, during }))
    }
}

impl Watching {
    /// Ends sampling (a scrape in flight is dropped, never waited for), scrapes once more, and gives the cell's
    /// pressure; None when no scrape answered. A cell that preempted gets a note, and so does one whose preemptions
    /// are unknown although the run reads the counter.
    pub(crate) async fn stop(mut self, ctx: &Ctx, id: &str, notes: &mut Vec<String>) -> Option<Pressure> {
        let a = self.0.take()?;
        a.stop.cancel();
        let _ = a.task.await;
        let end = scrape(ctx).await;
        // A scrape refused because the run's time is up says nothing about the server.
        let end_noted = ctx.client.deadline.left().is_ok();
        let during = std::mem::take(&mut *lock(&a.during));
        conclude(id, &a.start, &during, &end, a.expect_counter && end_noted, a.expect_counter, notes)
    }
}

/// A cell's pressure from the scrape just before it, those while it ran, and the one just after:
/// - the KV peak from the in-cell scrapes only (the ones around it read the server idle), absent without one;
/// - the preemptions as the counter at the end minus the counter at the start, only when both carry it, the process
///   start time (when exported) is the same throughout, and the counter never went down.
///
/// `note_end` and `expect_counter` say whether an unreadable end scrape and a missing counter are news.
fn conclude(
    id: &str,
    start: &Result<Reading, String>,
    during: &[Reading],
    end: &Result<Reading, String>,
    note_end: bool,
    expect_counter: bool,
    notes: &mut Vec<String>,
) -> Option<Pressure> {
    let samples = during.len() + usize::from(start.is_ok()) + usize::from(end.is_ok());
    if samples == 0 {
        return None;
    }
    let kv_peak = during.iter().filter_map(|r| r.kv).reduce(f64::max);
    let kv_peak_pct = kv_peak.map(|k| (k * 1000.0).round() / 10.0);
    let unknown = |why: String| format!("{id}: {why}: its preemptions are unknown");
    let preemptions = match (start, end) {
        (Err(e), _) => {
            if expect_counter {
                notes.push(unknown(format!("metrics unreadable just before the cell ({e})")));
            }
            None
        }
        (Ok(_), Err(e)) => {
            if note_end {
                notes.push(unknown(format!("metrics unreadable just after the cell ({e})")));
            }
            None
        }
        (Ok(s), Ok(e)) => {
            let all = || std::iter::once(s).chain(during).chain(std::iter::once(e));
            let boots: Vec<f64> = all().filter_map(|r| r.boot).collect();
            let counters: Vec<f64> = all().filter_map(|r| r.counter).collect();
            if boots.windows(2).any(|w| w[0] != w[1]) {
                notes.push(unknown("the server restarted during the cell (its process start time changed)".into()));
                None
            } else if counters.windows(2).any(|w| w[1] < w[0]) {
                notes.push(unknown("the preemption counter went backwards during the cell (a server restart?)".into()));
                None
            } else {
                match (s.counter, e.counter) {
                    (Some(a), Some(b)) => Some(b - a),
                    (None, None) if counters.is_empty() => {
                        if expect_counter {
                            notes.push(unknown("the metrics carried no preemption counter around the cell".into()));
                        }
                        None
                    }
                    _ => {
                        let at = match (s.counter, e.counter) {
                            (Some(_), _) => "before the cell, not after it",
                            (_, Some(_)) => "after the cell, not before it",
                            _ => "while the cell ran, not around it",
                        };
                        notes.push(unknown(format!("the preemption counter was exported only {at}")));
                        None
                    }
                }
            }
        }
    };
    if let Some(n) = preemptions.filter(|n| *n > 0.0) {
        let kv = kv_peak_pct.map_or_else(String::new, |k| format!(" (KV cache peak {k} %)"));
        notes.push(format!("{id}: {n} preemption(s) during the cell{kv}: its throughput includes recompute"));
    }
    Some(Pressure { samples: samples as u32, kv_peak_pct, preemptions })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(kv: Option<f64>, counter: Option<f64>, boot: Option<f64>) -> Reading {
        Reading { kv, counter, boot }
    }

    fn run(
        start: Result<Reading, String>,
        during: &[Reading],
        end: Result<Reading, String>,
    ) -> (Option<Pressure>, Vec<String>) {
        let mut notes = Vec::new();
        let p = conclude("floor@c4", &start, during, &end, true, true, &mut notes);
        (p, notes)
    }

    #[test]
    fn preemptions_are_end_minus_start_and_the_kv_peak_comes_from_inside_the_cell() {
        let idle = |n| r(Some(0.02), Some(n), Some(100.0));
        let (p, notes) = run(Ok(idle(5.0)), &[r(Some(0.9), Some(6.0), Some(100.0))], Ok(idle(8.0)));
        assert_eq!(p, Some(Pressure { samples: 3, kv_peak_pct: Some(90.0), preemptions: Some(3.0) }));
        assert_eq!(
            notes,
            ["floor@c4: 3 preemption(s) during the cell (KV cache peak 90 %): its throughput includes recompute"]
        );
        // A cell over before the first in-cell scrape: the idle reads around it are no peak.
        let (p, notes) = run(Ok(idle(5.0)), &[], Ok(idle(5.0)));
        assert_eq!(p, Some(Pressure { samples: 2, kv_peak_pct: None, preemptions: Some(0.0) }));
        assert!(notes.is_empty(), "{notes:?}");
    }

    #[test]
    fn a_counter_missing_at_either_end_gives_no_count_and_a_note() {
        let with = |n| r(Some(0.5), Some(n), None);
        let without = r(Some(0.5), None, None);
        // Appears mid-cell at 3: never a fabricated zero.
        let (p, notes) = run(Ok(without), &[with(3.0)], Ok(with(3.0)));
        assert_eq!(p.unwrap().preemptions, None);
        assert!(notes[0].contains("exported only after the cell"), "{notes:?}");
        // Gone at the end: no count from a mid-cell value.
        let (p, notes) = run(Ok(with(5.0)), &[with(5.0)], Ok(without));
        assert_eq!(p.unwrap().preemptions, None);
        assert!(notes[0].contains("exported only before the cell"), "{notes:?}");
        // Only mid-cell: no ends to subtract.
        let (p, notes) = run(Ok(without), &[with(4.0)], Ok(without));
        assert_eq!(p.unwrap().preemptions, None);
        assert!(notes[0].contains("exported only while the cell ran"), "{notes:?}");
        // Missing throughout, already noted for the run: silent.
        let mut notes = Vec::new();
        let p = conclude("c", &Ok(without), &[], &Ok(without), true, false, &mut notes);
        assert_eq!((p.unwrap().preemptions, notes.len()), (None, 0));
    }

    #[test]
    fn a_failed_scrape_at_either_end_says_why_the_count_is_missing() {
        let ok = r(Some(0.1), Some(1.0), None);
        let (p, notes) = run(Err("no answer within 2 s".into()), &[ok], Ok(ok));
        assert_eq!(p, Some(Pressure { samples: 2, kv_peak_pct: Some(10.0), preemptions: None }));
        assert_eq!(
            notes,
            ["floor@c4: metrics unreadable just before the cell (no answer within 2 s): its preemptions are unknown"]
        );
        let (p, notes) = run(Ok(ok), &[], Err("metrics endpoint returned HTTP 503".into()));
        assert_eq!(p.unwrap().preemptions, None);
        assert!(notes[0].contains("unreadable just after the cell (metrics endpoint returned HTTP 503)"), "{notes:?}");
        // Nothing answered: no pressure at all.
        let (p, _) = run(Err("refused".into()), &[], Err("refused".into()));
        assert_eq!(p, None);
    }

    #[test]
    fn a_restart_or_a_reset_drops_the_count() {
        // Another process at the end (a restart, or another replica behind one URL): the counter grew, but not here.
        let (p, notes) = run(Ok(r(Some(0.1), Some(10.0), Some(100.0))), &[], Ok(r(Some(0.1), Some(40.0), Some(200.0))));
        assert_eq!(p.unwrap().preemptions, None);
        assert!(notes[0].contains("restarted during the cell"), "{notes:?}");
        // A reset seen mid-cell, without a start time: the counter went down.
        let (p, notes) = run(Ok(r(None, Some(10.0), None)), &[r(None, Some(1.0), None)], Ok(r(None, Some(12.0), None)));
        assert_eq!(p.unwrap().preemptions, None);
        assert!(notes[0].contains("went backwards"), "{notes:?}");
    }
}
