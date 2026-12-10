//! The steady pass: c streams start together on warmed prompts, one prompt per stream, each forced to the same length.
//! Its window runs from the latest stream's `skip_steps`-th output frame to the earliest stream's last frame, so
//! exactly c streams decode and nothing prefills there.
//!
//! A batch engine steps every stream together, so the pass rebuilds the engine's step clock from all of their frames
//! ([`Clock`]): step time is the window's span over the steps in it, and a step on which a stream sent no frame (text
//! a detokenizer held back) is still a step, counted in the missing-frame share. Pooled frame gaps would read such a
//! skip as a slow step. Frames the clock gives no step of their own (one step's text split over frames, a buffering
//! proxy) are the bunched share; frames a client hiccup delivered at once are their steps. Streams whose frames do not
//! arrive together (interleaved batches, replicas) get a clock per group that does ([`share_steps`]). A stream alone
//! on its clock has no other to mark its silent steps: there, gaps of about two steps are counted, and frequent ones
//! flag the shape. With usage on every frame, per-stream decode is the tokens inside the window over its time;
//! without, a stream's whole life, whose share outside the window (its first steps, and the tail when fewer streams
//! ran) is reported.
//!
//! Successive steps are correlated, so the pass, never the frame, is the unit a comparison counts.

use serde_json::{Map, Value};

use super::receipt::PassStats;
use super::runner::{self, Stream, causes, decode_aggregate};
use super::{EARLY_STOP_FIX, patient};
use crate::check::Ctx;
use crate::http::{ApiError, ApiResult, Completion, SendOpts, now_s, round3};
use crate::stats::{mean, median};

/// A step gap over this many times the pass median is a stall.
const STALL_RATIO: f64 = 3.0;
/// A frame gap under the pass's mean frame gap over this ratio arrived bunched with its neighbour, and is left out of
/// the step estimate. The mean, not the median: once half the frames arrive in bursts, the median is itself a bunched
/// gap.
const BUNCH_RATIO: f64 = 5.0;
/// Over this share of a pass's window frames without a step of their own, frames are not steps.
pub const BUNCHED_SHARE: f64 = 0.05;
/// On clocks of one stream, over this share of step gaps nearest twice the median, pooled over a shape's passes, frames
/// are not steps: each is a skipped frame or a step twice as slow, which one stream cannot tell apart, and as skips they
/// would over-read step time by that share, as much as the default 1 % margin. A real server's one-stream passes showed
/// 0.4 % (one per pass, at the same position in every pass), and up to 1.8 % in single passes on a loaded host.
pub const DOUBLE_SHARE: f64 = 0.01;

/// The requests of one pass, in stream order, with when it ran.
pub(crate) struct Sent {
    pub done: Vec<ApiResult<Completion>>,
    /// Process-relative seconds at submission, the origin of the raw frame times.
    pub t0: f64,
    pub started_unix_s: f64,
    pub ended_unix_s: f64,
    /// Each request's `X-Request-Id`, when its caller numbered them.
    pub ids: Vec<Option<String>>,
}

/// `X-Request-Id`s for one block: 16 random hex digits drawn once, then a counter, so no id is derived from a prompt
/// and none repeats between a block's prefills, warm-ups and timed passes.
pub(crate) struct RequestIds(String, std::sync::atomic::AtomicU64);

impl RequestIds {
    pub(crate) fn new() -> RequestIds {
        RequestIds(crate::workload::nonce(), Default::default())
    }

    fn next(&self) -> String {
        format!("{}-{}", self.0, self.1.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
    }
}

pub(crate) fn unix_now() -> f64 {
    let now = chrono::Utc::now();
    now.timestamp() as f64 + f64::from(now.timestamp_subsec_micros()) / 1e6
}

/// Submits one request per prompt at once, each on its own task so a frame is timed when it arrives, and waits for
/// all of them; each with its own id when `ids` numbers them.
pub(crate) async fn send(ctx: &Ctx, prompts: Vec<Value>, extra: &Map<String, Value>, ids: Option<&RequestIds>) -> Sent {
    let ids: Vec<Option<String>> = prompts.iter().map(|_| ids.map(RequestIds::next)).collect();
    let (started_unix_s, t0) = (unix_now(), now_s());
    let tasks: Vec<_> = prompts
        .into_iter()
        .zip(ids.clone())
        .map(|(p, request_id)| {
            let (ctx, extra) = (ctx.clone(), extra.clone());
            let opts = SendOpts { request_id, ..patient(&ctx) };
            tokio::spawn(async move { ctx.client.chat_opts(p, extra, opts).await })
        })
        .collect();
    let mut done = Vec::with_capacity(tasks.len());
    for t in tasks {
        done.push(t.await.unwrap_or_else(|e| Err(ApiError::Transport(format!("stream task failed ({e})")))));
    }
    Sent { done, t0, started_unix_s, ended_unix_s: unix_now(), ids }
}

/// Every stream finished on its own terms with usage and exactly `max_tokens` generated; otherwise why not, for the
/// whole pass: one failed or short stream leaves it unmeasured, never a number from the others.
pub(crate) fn complete(done: &[ApiResult<Completion>], max_tokens: u64) -> Result<Vec<&Completion>, String> {
    let mut failures = Vec::new();
    let mut early = Vec::new();
    let mut ok = Vec::new();
    for r in done {
        match r {
            Err(e) => failures.push(e.to_string()),
            Ok(c) if !c.terminal_ok() => failures.push(format!("ended without a terminal finish ({:?})", c.finish)),
            Ok(c) => match c.gen_tokens() {
                None => failures.push("no usage.completion_tokens (stream usage dropped?)".into()),
                Some(n) if n < max_tokens => early.push(n),
                Some(_) => ok.push(c),
            },
        }
    }
    if !failures.is_empty() {
        return Err(format!("{} of {} stream(s) failed: {}", failures.len(), done.len(), causes(&failures)));
    }
    if !early.is_empty() {
        return Err(format!(
            "{} of {} stream(s) stopped before max_tokens {max_tokens} (shortest {}). {EARLY_STOP_FIX}",
            early.len(),
            done.len(),
            early.iter().min().copied().unwrap_or(0)
        ));
    }
    Ok(ok)
}

/// The engine's steps rebuilt from the frames of streams that share them: a frame within half a step of a cluster's
/// first frame joins that cluster. Anchoring on the first frame, not chaining frame to frame, keeps a late frame from
/// joining two steps. A stream's frames in one cluster over a quarter step apart mark a later step there (closer ones
/// are one step's text split over frames). From one cluster's last step to the next one's, the steps are the time
/// over the typical step, at most the frames one stream has in the later cluster: a stall with one frame per stream
/// is one slow step, and m frames after about m steps are m steps delivered at once (a client or network hiccup).
/// Delivery only ever delays a frame, so a cluster under half a step after the last one's last step holds that
/// step's late frames, not a step of its own.
struct Clock {
    /// When each cluster's last step arrived: its first frame, or a stream's frame over a quarter step after its
    /// previous one there.
    ends: Vec<f64>,
    /// Engine steps from the first cluster to each one's last step.
    steps: Vec<u64>,
    /// Frames of each member stream in each cluster.
    count: Vec<Vec<u32>>,
    /// The cluster of each member stream's every frame.
    of: Vec<Vec<usize>>,
    /// The window's first and last clusters: those of the first frame at or after its start and the last frame at
    /// or before its end.
    first: usize,
    last: usize,
}

impl Clock {
    fn new(members: &[&Completion], step: f64, start: f64, end: f64) -> Result<Clock, String> {
        let (join, split) = (step / 2.0, step / 4.0);
        let mut frames: Vec<(f64, usize, usize)> = members
            .iter()
            .enumerate()
            .flat_map(|(s, c)| c.step_times.iter().enumerate().map(move |(i, t)| (*t, s, i)))
            .collect();
        frames.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut of: Vec<Vec<usize>> = members.iter().map(|c| vec![0; c.step_times.len()]).collect();
        let (mut times, mut ends, mut count) = (Vec::<f64>::new(), Vec::new(), Vec::<Vec<u32>>::new());
        // Per cluster, the most steps one stream marked in it (`apart`); per stream, its steps there and last frame.
        let mut apart = Vec::<u32>::new();
        let (mut began, mut previous) = (vec![0u32; members.len()], vec![f64::NEG_INFINITY; members.len()]);
        for &(t, s, i) in &frames {
            if times.last().is_none_or(|t0| t - t0 > join) {
                times.push(t);
                ends.push(t);
                count.push(vec![0; members.len()]);
                apart.push(1);
                began.iter_mut().for_each(|b| *b = 0);
            }
            let j = times.len() - 1;
            of[s][i] = j;
            count[j][s] += 1;
            if began[s] == 0 || t - previous[s] > split {
                began[s] += 1;
                if began[s] > apart[j] {
                    (apart[j], ends[j]) = (began[s], t);
                }
            }
            previous[s] = t;
        }
        let first = frames.iter().find(|f| f.0 >= start).map(|f| of[f.1][f.2]);
        let last = frames.iter().rev().find(|f| f.0 <= end).map(|f| of[f.1][f.2]);
        let Some((first, last)) = first.zip(last).filter(|(a, b)| b > a) else {
            return Err("no steady window: a stream ended before the latest one reached its first steady frame".into());
        };
        let gaps: Vec<f64> = (first + 1..=last).map(|j| ends[j] - ends[j - 1]).collect();
        let typical = median(&gaps).filter(|m| *m > 0.0).ok_or("no step gap inside the steady window")?;
        let mut steps = vec![0u64; times.len()];
        for j in 1..times.len() {
            let held = count[j].iter().copied().max().unwrap_or(0);
            let n = ((ends[j] - ends[j - 1]) / typical).round().clamp(0.0, f64::from(held)) as u64;
            if n == 0 {
                // Late frames of the last cluster's last step: they are that step's.
                ends[j] = ends[j - 1];
                let late = std::mem::replace(&mut count[j], vec![0; members.len()]);
                count[j - 1].iter_mut().zip(late).for_each(|(k, l)| *k += l);
            }
            steps[j] = steps[j - 1] + n;
        }
        Ok(Clock { ends, steps, count, of, first, last })
    }

    /// Steps and seconds between two clusters' last steps.
    fn between(&self, a: usize, b: usize) -> (u64, f64) {
        (self.steps[b] - self.steps[a], self.ends[b] - self.ends[a])
    }

    /// Steps a member should have sent a frame on that it did not, and the member-steps they are counted against,
    /// over the window.
    fn missing(&self) -> (u64, u64) {
        let (mut missing, mut slots) = (0, 0);
        for j in self.first..=self.last {
            let n = if j == self.first { 1 } else { self.steps[j] - self.steps[j - 1] };
            missing += self.count[j].iter().map(|k| n.saturating_sub(u64::from(*k))).sum::<u64>();
            slots += n * self.count[j].len() as u64;
        }
        (missing, slots)
    }

    /// Window frames without a step of their own (a member's frames beyond the steps since its previous frame: one
    /// step's text split over frames, or frames closer than steps), and the window's frames. A burst after a hiccup
    /// is its steps.
    fn bunched(&self) -> (u64, u64) {
        let (mut bunched, mut frames) = (0, 0);
        for of in &self.of {
            let (mut before, mut run) = (None, 0);
            for (i, &j) in of.iter().enumerate() {
                if i > 0 && of[i - 1] != j {
                    (before, run) = (Some(of[i - 1]), 0);
                }
                run += 1;
                if (self.first..=self.last).contains(&j) {
                    frames += 1;
                    if run > before.map_or(1, |p| self.steps[j] - self.steps[p]) {
                        bunched += 1;
                    }
                }
            }
        }
        (bunched, frames)
    }
}

/// Streams that share one step clock, grouped: two share it when, from either one's frames in the window, the median
/// distance to the other's nearest frame is under an eighth of a step. A batch engine puts every stream in one group
/// (a real server's frames of one step arrive within 1.4 ms at 11 to 28 ms steps); interleaved batches (pipeline
/// stages, at least a quarter step apart up to four) or replicas behind a router each get their own.
fn share_steps(streams: &[&Completion], start: f64, end: f64, step: f64) -> Vec<Vec<usize>> {
    let apart = |s: &Completion, t: &Completion| -> f64 {
        let near: Vec<f64> = s
            .step_times
            .iter()
            .filter(|f| (start..=end).contains(*f))
            .map(|f| {
                let i = t.step_times.partition_point(|g| g < f);
                let after = t.step_times.get(i).map(|g| g - f);
                let before = i.checked_sub(1).map(|k| f - t.step_times[k]);
                after.into_iter().chain(before).fold(f64::INFINITY, f64::min)
            })
            .collect();
        median(&near).unwrap_or(f64::INFINITY)
    };
    let mut root: Vec<usize> = (0..streams.len()).collect();
    fn find(root: &mut [usize], mut i: usize) -> usize {
        while root[i] != i {
            root[i] = root[root[i]];
            i = root[i];
        }
        i
    }
    for s in 0..streams.len() {
        for t in s + 1..streams.len() {
            if apart(streams[s], streams[t]).max(apart(streams[t], streams[s])) < step / 8.0 {
                let (a, b) = (find(&mut root, s), find(&mut root, t));
                root[a] = b;
            }
        }
    }
    let mut groups: std::collections::BTreeMap<usize, Vec<usize>> = std::collections::BTreeMap::new();
    for s in 0..streams.len() {
        let r = find(&mut root, s);
        groups.entry(r).or_default().push(s);
    }
    groups.into_values().collect()
}

/// One stream's decode inside the pass's window, from usage on every frame: its tokens and seconds there, and the
/// share of its own steps past `skip_steps` that the window held.
#[derive(Debug, Clone, Copy)]
pub(crate) struct InWindow {
    pub tokens: u64,
    pub seconds: f64,
    pub share: f64,
}

/// The pass's numbers over its steady window, or why it has none.
pub(crate) fn analyze(
    done: &[ApiResult<Completion>],
    max_tokens: u64,
    skip_steps: usize,
    concurrency: u32,
) -> Result<PassStats, String> {
    analyze_streams(done, max_tokens, skip_steps, concurrency).map(|a| a.0)
}

/// [`analyze`], with each stream's decode inside the window in stream order; empty unless every frame carried usage.
pub(crate) fn analyze_streams(
    done: &[ApiResult<Completion>],
    max_tokens: u64,
    skip_steps: usize,
    concurrency: u32,
) -> Result<(PassStats, Vec<InWindow>), String> {
    let streams = complete(done, max_tokens)?;
    let skip = skip_steps.max(1);
    if let Some(n) = streams.iter().map(|c| c.step_times.len()).find(|n| *n <= skip) {
        return Err(format!("a stream streamed {n} output frames, not more than skip_steps {skip}"));
    }
    let start = streams.iter().map(|c| c.step_times[skip - 1]).fold(f64::MIN, f64::max);
    let end = streams.iter().filter_map(|c| c.step_times.last().copied()).fold(f64::MAX, f64::min);
    if end <= start {
        return Err(format!("no steady window: a stream ended before the latest one reached frame {skip}"));
    }
    let lives: Vec<f64> = streams.iter().map(|c| c.step_times[c.step_times.len() - 1] - c.step_times[0]).collect();
    let mean_life = mean(&lives).unwrap_or(0.0);
    if mean_life > 0.0 && (end - start) < 0.05 * mean_life {
        return Err(format!(
            "no steady window: overlap {:.3} s is under 5 % of mean stream life {:.3} s (prefill skew or short answer_tokens)",
            end - start,
            mean_life
        ));
    }
    let mut frame_gaps = Vec::new();
    for c in &streams {
        let inside: Vec<f64> = c.step_times.iter().copied().filter(|t| (start..=end).contains(t)).collect();
        if inside.len() < 4 {
            return Err(format!(
                "no steady window: a stream sent only {} frame(s) inside the {:.3} s overlap",
                inside.len(),
                end - start
            ));
        }
        frame_gaps.extend(inside.windows(2).map(|w| (w[1] - w[0]) * 1000.0));
    }
    let mean_gap = mean(&frame_gaps).filter(|m| *m > 0.0).ok_or("no frame gap inside the steady window")?;
    let is_bunched = |g: f64| g < mean_gap / BUNCH_RATIO;
    // A step: a stream's median frame gap, bunched gaps left out, so every tolerance follows the pass.
    let spaced: Vec<f64> = frame_gaps.iter().copied().filter(|g| !is_bunched(*g)).collect();
    let step = median(&spaced).unwrap_or(mean_gap) / 1000.0;
    let groups = share_steps(&streams, start, end, step);
    let mut clocks = Vec::new();
    let mut home = vec![(0, 0); streams.len()];
    for (k, g) in groups.iter().enumerate() {
        let members: Vec<&Completion> = g.iter().map(|&s| streams[s]).collect();
        clocks.push(Clock::new(&members, step, start, end)?);
        for (i, &s) in g.iter().enumerate() {
            home[s] = (k, i);
        }
    }

    // Step gaps of every clock; those of one-stream clocks also apart, where nothing marks a skipped frame.
    let (mut step_gaps, mut lone, mut steps, mut span, mut window) = (Vec::new(), Vec::new(), 0, 0.0, 0.0);
    let (mut missing, mut slots, mut bunched, mut frames_in) = (0, 0, 0, 0);
    for (clock, g) in clocks.iter().zip(&groups) {
        for j in clock.first + 1..=clock.last {
            let (n, dt) = clock.between(j - 1, j);
            let gap = std::iter::repeat_n(dt * 1000.0 / n.max(1) as f64, n as usize);
            if g.len() == 1 {
                lone.extend(gap.clone());
            }
            step_gaps.extend(gap);
        }
        let (n, dt) = clock.between(clock.first, clock.last);
        (steps, span, window) = (steps + n, span + dt, f64::max(window, dt));
        let (m, s) = clock.missing();
        (missing, slots) = (missing + m, slots + s);
        let (b, f) = clock.bunched();
        (bunched, frames_in) = (bunched + b, frames_in + f);
    }
    let p50 = median(&step_gaps).filter(|m| *m > 0.0).ok_or("no step gap inside the steady window")?;
    let step_ms = span * 1000.0 / steps as f64;
    let steady: Vec<f64> = step_gaps.iter().copied().filter(|g| *g <= STALL_RATIO * p50).collect();
    let doubles = lone.iter().filter(|g| (1.5..2.5).contains(&(**g / p50))).count();

    let exact = streams
        .iter()
        .all(|c| c.step_tokens.len() == c.step_times.len() && c.step_tokens.windows(2).all(|w| w[0] <= w[1]));
    let (mut window_tokens, mut window_steps, mut inside) = (0u64, 0u64, Vec::new());
    let (mut life_steps, mut stream_steps, mut life_s, mut outside_s) = (0u64, 0u64, 0.0, 0.0);
    for (s, c) in streams.iter().enumerate() {
        let (k, i) = home[s];
        let (clock, o) = (&clocks[k], &clocks[k].of[i]);
        let (lived, _) = clock.between(o[0], o[o.len() - 1]);
        (life_steps, stream_steps) = (life_steps + lived + 1, stream_steps + lived);
        let life = c.step_times[c.step_times.len() - 1] - c.step_times[0];
        (life_s, outside_s) = (life_s + life, outside_s + (life - clock.between(clock.first, clock.last).1).max(0.0));
        if exact {
            let a = o.iter().position(|j| *j >= clock.first);
            let b = o.iter().rposition(|j| *j <= clock.last);
            let (a, b) = a.zip(b).filter(|(a, b)| a < b).ok_or("a stream sent under two frames in the window")?;
            let (n, _) = clock.between(o[a], o[b]);
            let stream_dt = c.step_times[b] - c.step_times[a];
            if n == 0 || stream_dt <= 0.0 {
                return Err("a stream had no step span inside the steady window".into());
            }
            let tokens = c.step_tokens[b] - c.step_tokens[a];
            (window_tokens, window_steps) = (window_tokens + tokens, window_steps + n);
            let (own, _) = clock.between(o[skip - 1], o[o.len() - 1]);
            let share = (n as f64 / own.max(1) as f64).min(1.0);
            inside.push(InWindow { tokens, seconds: stream_dt, share });
        }
    }
    let window_rates: Vec<f64> = inside.iter().map(|w| w.tokens as f64 / w.seconds).collect();
    let gen_tokens: u64 = streams.iter().filter_map(|c| c.gen_tokens()).sum();
    let tokens_per_step =
        if exact { window_tokens as f64 / window_steps as f64 } else { gen_tokens as f64 / life_steps as f64 };
    let rates: Vec<Stream> = streams.iter().filter_map(|c| runner::stream(c)).collect();
    if rates.len() != streams.len() {
        return Err("a stream had no decode span (one token, or every frame at one instant)".into());
    }
    let (per_stream, aggregate) = if exact {
        (window_rates.clone(), Some(window_rates.iter().sum::<f64>()))
    } else {
        (rates.iter().map(|s| s.rate).collect(), decode_aggregate(&rates, concurrency))
    };
    let ttft: Vec<f64> = streams.iter().map(|c| c.step_times[0] - c.t_submit).collect();
    let frames: usize = streams.iter().map(|c| c.step_times.len()).sum();
    let stats = PassStats {
        window_s: round3(window),
        gaps: step_gaps.len() as u32,
        step_ms: round3(step_ms),
        step_ms_p50: round3(p50),
        stalls: (step_gaps.len() - steady.len()) as u32,
        step_ms_ex_stalls: round3(mean(&steady).unwrap_or(p50)),
        clocks: clocks.len() as u32,
        missing_frames: round6(missing as f64 / slots.max(1) as f64),
        double_gaps: round6(doubles as f64 / lone.len().max(1) as f64),
        lone_gaps: Some(lone.len() as u32),
        bunched: round3(bunched as f64 / frames_in.max(1) as f64),
        tokens_per_step: round3(tokens_per_step),
        tokens_per_step_exact: exact,
        decode_tok_s_p50: round3(median(&per_stream).unwrap_or(0.0)),
        decode_in_window: exact,
        decode_aggregate_tok_s: aggregate.map(round3),
        tail_share: round6(outside_s / life_s.max(f64::MIN_POSITIVE)),
        ttft_s_p50: round3(median(&ttft).unwrap_or(0.0)),
        gen_tokens,
        frames: frames as u32,
        stream_steps,
    };
    Ok((stats, inside))
}

pub(crate) fn round6(x: f64) -> f64 {
    (x * 1e6).round() / 1e6
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http::Usage;

    /// A finished stream submitted at 0 whose frames come every `step` seconds from `offset` steps on, `per` tokens
    /// each, with usage on every frame when `continuous`.
    fn stream(offset: usize, step: f64, frames: usize, per: u64, continuous: bool) -> Completion {
        let times: Vec<f64> = (offset..offset + frames).map(|i| step * i as f64).collect();
        Completion {
            finish: Some("length".into()),
            done: true,
            usage: Some(Usage { completion_tokens: Some(per * frames as u64), ..Default::default() }),
            step_tokens: if continuous { (1..=frames as u64).map(|k| k * per).collect() } else { Vec::new() },
            frame_times: times.clone(),
            step_times: times,
            ..Default::default()
        }
    }

    /// Drops the frames at these indexes: their tokens arrive with the next frame, as when a detokenizer holds text.
    fn skip(mut c: Completion, frames: impl Fn(usize) -> bool) -> Completion {
        let keep: Vec<usize> = (0..c.step_times.len()).filter(|i| !frames(*i)).collect();
        c.step_times = keep.iter().map(|i| c.step_times[*i]).collect();
        if !c.step_tokens.is_empty() {
            c.step_tokens = keep.iter().map(|i| c.step_tokens[*i]).collect();
        }
        c.frame_times = c.step_times.clone();
        c
    }

    fn ok(cs: Vec<Completion>) -> Vec<ApiResult<Completion>> {
        cs.into_iter().map(Ok).collect()
    }

    #[test]
    fn the_window_spans_the_steps_all_streams_decode_together() {
        // Two streams of 100 frames, 10 ms apart, the second starting 50 ms later: the window opens at the second
        // stream's 16th frame (0.2 s) and closes at the first stream's last frame (0.99 s): 79 steps.
        let done = ok(vec![stream(0, 0.01, 100, 2, true), stream(5, 0.01, 100, 2, true)]);
        let p = analyze(&done, 200, 16, 2).unwrap();
        assert_eq!((p.window_s, p.gaps, p.step_ms, p.step_ms_p50, p.stalls), (0.79, 79, 10.0, 10.0, 0));
        assert_eq!((p.missing_frames, p.double_gaps, p.bunched), (0.0, 0.0, 0.0));
        assert_eq!((p.frames, p.gen_tokens, p.stream_steps), (200, 400, 198));
        assert_eq!((p.tokens_per_step, p.tokens_per_step_exact), (2.0, true));
        // Two tokens per 10 ms step inside the window, for both streams; together twice that.
        assert_eq!((p.decode_tok_s_p50, p.decode_in_window, p.decode_aggregate_tok_s), (200.0, true, Some(400.0)));
        // Each stream decoded 0.99 s, 0.2 s of it outside the window.
        assert_eq!((p.tail_share, p.ttft_s_p50), (round6(0.4 / 1.98), 0.025));
    }

    #[test]
    fn a_frame_a_stream_skipped_is_still_a_step() {
        // Four streams on one 10 ms clock, starting 0 to 3 steps apart; each holds back every 7th frame at its own
        // phase. Pooled frame gaps would read 10 ms × 7 / 6; the clock reads the steps.
        let done = ok((0..4)
            .map(|k| skip(stream(k, 0.01, 200, 2, true), |i| (21..190).contains(&i) && (i + 2 * k).is_multiple_of(7)))
            .collect());
        let p = analyze(&done, 400, 16, 4).unwrap();
        assert_eq!((p.step_ms, p.step_ms_p50, p.stalls, p.double_gaps), (10.0, 10.0, 0, 0.0), "{p:?}");
        assert!((p.missing_frames - 1.0 / 7.0).abs() < 0.01, "{p:?}");
        // The held tokens arrive with the next frame: still two per step, and 200 tokens per second per stream.
        assert_eq!((p.tokens_per_step, p.decode_tok_s_p50), (2.0, 200.0), "{p:?}");
        // Every stream took part in every step from its first frame to its last.
        assert_eq!(p.stream_steps, 4 * 199);
        // Without usage on every frame: the whole streams' tokens over their steps, and their own first-to-last rate.
        let done = ok((0..4)
            .map(|k| skip(stream(k, 0.01, 200, 2, false), |i| (21..190).contains(&i) && (i + 2 * k).is_multiple_of(7)))
            .collect());
        let p = analyze(&done, 400, 16, 4).unwrap();
        assert_eq!((p.step_ms, p.tokens_per_step, p.tokens_per_step_exact), (10.0, 2.0, false), "{p:?}");
        assert_eq!((p.decode_tok_s_p50, p.decode_in_window), (round3(399.0 / 1.99), false), "{p:?}");
        assert!(p.tail_share > 0.0 && p.tail_share < 0.2, "{p:?}");
    }

    #[test]
    fn streams_on_interleaved_batches_get_a_clock_each() {
        let shift = |mut c: Completion, by: f64| {
            c.step_times.iter_mut().for_each(|t| *t += by);
            c.frame_times = c.step_times.clone();
            c
        };
        // Pipeline-style: streams 0 and 1 step together, 2 and 3 half a step later; each holds back some frames, which
        // its partner's frames mark.
        let held = |k: usize| move |i: usize| (21..190).contains(&i) && (i + 3 * k).is_multiple_of(11);
        let done =
            ok((0..4).map(|k| shift(skip(stream(0, 0.01, 200, 2, true), held(k)), 0.005 * (k / 2) as f64)).collect());
        let p = analyze(&done, 400, 16, 4).unwrap();
        assert_eq!((p.clocks, p.step_ms, p.step_ms_p50, p.stalls, p.double_gaps), (2, 10.0, 10.0, 0, 0.0), "{p:?}");
        assert!(p.missing_frames > 0.05, "{p:?}");
        assert_eq!((p.tokens_per_step, p.decode_tok_s_p50), (2.0, 200.0), "{p:?}");
        // Four stages a quarter step apart, one stream each: nothing marks a held frame, so its gap of two steps is
        // counted (and read as one slow step).
        let held = |k: usize| move |i: usize| (21..190).contains(&i) && (i + k).is_multiple_of(25);
        let done = ok((0..4).map(|k| shift(skip(stream(0, 0.01, 200, 1, true), held(k)), 0.0025 * k as f64)).collect());
        let p = analyze(&done, 200, 16, 4).unwrap();
        assert_eq!((p.clocks, p.missing_frames, p.step_ms_p50), (4, 0.0, 10.0), "{p:?}");
        assert!(p.double_gaps > DOUBLE_SHARE && p.step_ms > 10.3, "{p:?}");
    }

    #[test]
    fn frames_a_hiccup_delivered_at_once_are_their_steps() {
        // Two streams on a 10 ms clock; the client reads nothing between 0.40 s and 0.45 s, then the frames of those
        // six steps at once, 2 ms later.
        let late = |mut c: Completion| {
            for t in c.step_times.iter_mut().filter(|t| (0.395..0.452).contains(*t)) {
                *t = 0.452;
            }
            c
        };
        let done = ok(vec![late(stream(0, 0.01, 100, 1, true)), late(stream(0, 0.01, 100, 1, true))]);
        let p = analyze(&done, 100, 16, 2).unwrap();
        assert_eq!(
            (p.step_ms, p.step_ms_p50, p.stalls, p.missing_frames, p.bunched),
            (10.0, 10.0, 0, 0.0, 0.0),
            "{p:?}"
        );
        // Step 40's frames 3 ms late, step 41's 6.5 ms late, step 42's on time: 41 and 42 arrive in one cluster, 3.5 ms
        // apart, after a gap of only 1.35 steps; still two steps.
        let late = |mut c: Completion| {
            (c.step_times[40], c.step_times[41]) = (0.403, 0.4165);
            c
        };
        let done = ok(vec![late(stream(0, 0.01, 100, 1, true)), late(stream(0, 0.01, 100, 1, true))]);
        let p = analyze(&done, 100, 16, 2).unwrap();
        assert_eq!((p.step_ms, p.tokens_per_step, p.missing_frames), (10.0, 1.0, 0.0), "{p:?}");
    }

    #[test]
    fn a_frame_one_stream_received_late_stays_on_its_step() {
        // Four streams on a 10 ms clock; one stream's frame of step 30, 50 or 70 arrives 3, 6 or 8.5 ms late (its
        // client task was busy), its next one on time, and another's of steps 80 and 81 8 and 3 ms late. Each late
        // frame is its step's, never a step of its own.
        let late = |mut c: Completion, k: usize| {
            for (i, s, d) in [(30, 1, 0.003), (50, 2, 0.006), (70, 3, 0.0085), (80, 0, 0.008), (81, 0, 0.003)] {
                if s == k {
                    c.step_times[i] += d;
                }
            }
            c
        };
        let done = ok((0..4).map(|k| late(stream(0, 0.01, 100, 1, true), k)).collect());
        let p = analyze(&done, 100, 16, 4).unwrap();
        assert_eq!(
            (p.step_ms, p.step_ms_p50, p.stalls, p.stream_steps, p.bunched),
            (10.0, 10.0, 0, 4 * 99, 0.0),
            "{p:?}"
        );
    }

    #[test]
    fn text_split_over_two_frames_of_one_step_counts_once() {
        // One stream whose last step arrives as three frames within half a millisecond (text, then the finish).
        let mut c = stream(0, 0.01, 100, 1, false);
        c.step_times.extend([0.9902, 0.9905]);
        c.usage = Some(Usage { completion_tokens: Some(100), ..Default::default() });
        let p = analyze(&ok(vec![c]), 100, 16, 1).unwrap();
        assert_eq!((p.gaps, p.step_ms, p.bunched > 0.0), (84, 10.0, true), "{p:?}");
        assert_eq!(p.tokens_per_step, 1.0, "{p:?}");
    }

    #[test]
    fn one_stream_counts_gaps_of_about_two_steps() {
        // Every 20th frame held back: one stream cannot tell a skipped frame from a slow step, so the gaps are counted
        // and step time includes them.
        let c = skip(stream(0, 0.01, 200, 1, true), |i| i > 16 && i.is_multiple_of(20));
        let p = analyze(&ok(vec![c]), 200, 16, 1).unwrap();
        assert!(p.double_gaps > DOUBLE_SHARE && p.missing_frames == 0.0, "{p:?}");
        assert!(p.step_ms > 10.4 && p.step_ms_p50 == 10.0 && p.stalls == 0, "{p:?}");
    }

    #[test]
    fn a_stall_is_counted_and_left_out_of_the_steady_mean() {
        let mut s = stream(0, 0.01, 100, 1, true);
        // Frame 50 onwards 40 ms late: one 50 ms step among 10 ms ones.
        for t in &mut s.step_times[50..] {
            *t += 0.04;
        }
        let p = analyze(&ok(vec![s]), 100, 16, 1).unwrap();
        assert_eq!((p.gaps, p.stalls, p.step_ms_p50, p.step_ms_ex_stalls), (84, 1, 10.0, 10.0));
        assert_eq!(p.step_ms, round3((83.0 * 10.0 + 50.0) / 84.0));
    }

    #[test]
    fn bunched_frames_are_measured_and_whole_request_ratios_say_so() {
        // Frames in pairs 1 µs apart, a pair per step: every other frame has no step of its own.
        let mut s = stream(0, 0.01, 100, 3, false);
        for (i, t) in s.step_times.iter_mut().enumerate() {
            *t = (i / 2) as f64 * 0.02 + (i % 2) as f64 * 1e-6;
        }
        let p = analyze(&ok(vec![s]), 300, 4, 1).unwrap();
        assert!(p.bunched > BUNCHED_SHARE && (p.bunched - 0.5).abs() < 0.02, "{p:?}");
        // No usage on the frames: 300 tokens over 100 steps, flagged as the whole request's ratio.
        let p = analyze(&ok(vec![stream(0, 0.01, 100, 3, false)]), 300, 4, 1).unwrap();
        assert_eq!((p.tokens_per_step, p.tokens_per_step_exact), (3.0, false));
    }

    #[test]
    fn short_failed_or_unsynchronized_passes_have_no_numbers() {
        let early = analyze(&ok(vec![stream(0, 0.01, 100, 1, true)]), 128, 16, 1).unwrap_err();
        assert!(early.contains("stopped before max_tokens 128 (shortest 100)"), "{early}");
        let failed = vec![Ok(stream(0, 0.01, 100, 1, true)), Err(ApiError::Transport("reset".into()))];
        let failed = analyze(&failed, 100, 16, 2).unwrap_err();
        assert!(failed.starts_with("1 of 2 stream(s) failed: reset"), "{failed}");
        let mut no_usage = stream(0, 0.01, 100, 1, true);
        no_usage.usage = None;
        assert!(analyze(&ok(vec![no_usage]), 100, 16, 1).unwrap_err().contains("no usage.completion_tokens"));
        // The second stream starts after the first one ended.
        let apart = analyze(&ok(vec![stream(0, 0.01, 50, 1, true), stream(100, 0.01, 50, 1, true)]), 50, 16, 2);
        assert!(apart.unwrap_err().starts_with("no steady window"));
        let few = analyze(&ok(vec![stream(0, 0.01, 10, 10, true)]), 100, 16, 1).unwrap_err();
        assert!(few.contains("10 output frames"), "{few}");
    }
}
