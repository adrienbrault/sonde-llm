use super::*;

/// Tokens per filler word and per code line on this server, measured once per block on a fixed text.
pub(super) struct Sizing {
    per_word: Option<Result<f64, String>>,
    per_line: Option<Result<f64, String>>,
}

impl Sizing {
    pub(super) async fn new(ctx: &Ctx, shapes: &[ShapeConfig]) -> Sizing {
        let wants = |k: ContentKind| shapes.iter().any(|s| s.content == k);
        let per_word = match wants(ContentKind::Prose) {
            true => Some(cliff::tokens_per_word(ctx, SIZING_SEED).await.map(|(t, _)| t).map_err(|e| e.to_string())),
            false => None,
        };
        let per_line = match wants(ContentKind::Code) {
            true => Some(code_ctx::tokens_per_line(ctx, SIZING_SEED).await.map_err(|e| e.to_string())),
            false => None,
        };
        Sizing { per_word, per_line }
    }

    /// Filler words or code lines for the shape's context.
    pub(super) fn units(&self, shape: &ShapeConfig) -> Result<usize, String> {
        let rate = match shape.content {
            ContentKind::Prose => &self.per_word,
            ContentKind::Code => &self.per_line,
        };
        match rate {
            Some(Ok(per)) => Ok(cliff::words_for(shape.context_tokens, *per)),
            Some(Err(e)) => Err(format!("prompt sizing failed ({e})")),
            None => Err("prompt sizing was not run".into()),
        }
    }
}

/// A prompt's identity: no two (seed, block, shape, set, stream) share it, and it leads the prompt, so prompts of
/// different blocks differ from their first token and no prefix cache serves one with another.
pub(super) fn tag(seed: &str, block: u32, shape: &str, set: usize, stream: usize) -> String {
    let d = Sha256::digest(format!("{seed}\u{1f}{block}\u{1f}{shape}\u{1f}{set}\u{1f}{stream}").as_bytes());
    hex::encode(&d[..8])
}

pub(crate) fn prompt(kind: ContentKind, units: usize, tag: &str, question: &BenchPrompt) -> Value {
    let content = match kind {
        ContentKind::Prose => format!("[{tag}] {PREFIX_LEAD}\n{}\n\n{}", filler(units, tag), question.text),
        ContentKind::Code => format!("[{tag}]\n```rust\n{}```\n\n{}", code_text(units, tag), code_ctx::TASK),
    };
    json!([{"role": "user", "content": content}])
}

/// Bench request extras, then the shape's own, then continuous usage when the profile asks for it.
pub(super) fn request(ctx: &Ctx, shape: &ShapeConfig, max_tokens: u64) -> Map<String, Value> {
    let mut r = bench_request(ctx, max_tokens);
    r.extend(shape.request.clone());
    if ctx.profile.bench.continuous_usage {
        r.insert("stream_options".into(), json!({"continuous_usage_stats": true}));
    }
    r
}

pub(super) struct Job<'a> {
    pub(super) opts: &'a MeasureOptions,
    pub(super) dataset: &'a [BenchPrompt],
    pub(super) shape: &'a ShapeConfig,
    pub(super) counters_on: bool,
    pub(super) ids: &'a pass::RequestIds,
}

/// Each failed request of a pass to the caller's sink, after one `/v1/models` read: `engine_alive` true when it lists
/// models, false otherwise, null when no time was left to ask. Its position, id, error kind, status and category, and
/// the reply the error kept (at most 400 bytes): its size and sha256, and its text with credential shapes redacted.
/// Whether a failed request is reported: a time budget that ran out says nothing of the host, so its own timeouts
/// are no failed request; any other error (an HTTP reply, a broken stream) still is.
pub(super) fn reported(budget_expired: bool, e: &crate::http::ApiError) -> bool {
    !(budget_expired && e.is_timeout())
}

pub(super) async fn failed(ctx: &Ctx, job: &Job<'_>, sent: &Sent, (phase, at, batch): (&str, Option<usize>, usize)) {
    let expired = ctx.client.deadline.left().is_err();
    let errors: Vec<(usize, &crate::http::ApiError)> = sent
        .done
        .iter()
        .enumerate()
        .filter_map(|(i, r)| r.as_ref().err().filter(|e| reported(expired, e)).map(|e| (i, e)))
        .collect();
    let Some(sink) = job.opts.failures.as_ref().filter(|_| !errors.is_empty()) else { return };
    let alive = match expired {
        true => None,
        false => Some(ctx.client.scoped(ctx.client.deadline.capped(ALIVE_S)).models().await.is_ok()),
    };
    for (stream, e) in errors {
        let reply = e.status().map(|_| e.body());
        let redacted = reply.map(|r| {
            let rules = crate::hygiene::credential_rules();
            rules.iter().fold(r.to_string(), |t, x| x.re.replace_all(&t, NoExpand(&format!("[{}]", x.label))).into())
        });
        let _ = sink.send(json!({"shape": job.shape.id, "phase": phase, "pass": at, "batch": batch, "stream": stream,
            "request_id": sent.ids[stream], "error_kind": e.kind(), "status": e.status(),
            "error_category": reply.map(error_category), "reply_bytes": reply.map(str::len),
            "reply_sha256": reply.map(|r| sha256_bytes(r.as_bytes())), "engine_alive": alive, "reply": redacted}));
    }
}

pub(super) async fn measure_shape(
    ctx: &Ctx,
    job: &Job<'_>,
    units: Result<usize, String>,
    raw: &mut Vec<RawStream>,
    notes: &mut Vec<String>,
) -> MeasuredShape {
    let (shape, opts) = (job.shape, job.opts);
    let mut m = MeasuredShape {
        shape: shape.clone(),
        context_units: 0,
        prompt_tokens_p50: None,
        prompts_sha256: String::new(),
        passes: Vec::new(),
        summary: None,
        unmeasured: None,
        flags: Vec::new(),
        counters: None,
        retried: false,
        void: None,
        void_kind: None,
        prefix: None,
        contention: None,
        profile: None,
    };
    let units = match units {
        Ok(u) => u,
        Err(e) => {
            m.unmeasured = Some(e);
            return m;
        }
    };
    m.context_units = units;
    if shape.kind == ShapeKind::WarmAppendContention {
        return measure_warm_append_contention(ctx, job, m, units, notes).await;
    }
    let c = shape.concurrency as usize;
    // `identical` and `kernel` reuse one prompt set, so nothing prefills again; `numerics` draws a set per pass.
    let set_of = |p: usize| match opts.class {
        ChangeClass::Identical | ChangeClass::Kernel => 0,
        ChangeClass::Numerics => p,
    };
    let strata = Strata::new(job.dataset);
    let sets: BTreeMap<usize, Vec<Value>> = (0..shape.passes)
        .map(set_of)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .map(|set| {
            let prompts = (0..c)
                .map(|i| {
                    let question = strata.nth(set * c + i).expect("a dataset holds prompts");
                    prompt(shape.content, units, &tag(&opts.seed, prompt_block(opts), &shape.id, set, i), question)
                })
                .collect();
            (set, prompts)
        })
        .collect();
    let mut digest = Sha256::new();
    for p in 0..shape.passes {
        digest.update(serde_json::to_vec(&sets[&set_of(p)]).unwrap_or_default());
    }
    m.prompts_sha256 = format!("sha256:{}", hex::encode(digest.finalize()));

    // Every prompt set is prefilled before the warm-up, so what runs just before each timed pass is the same in both
    // arms of a same-boot pair, whichever ran first (the second one's prefills hit the cache the first one filled).
    for (set, prompts) in &sets {
        let pre = pass::send(ctx, prompts.clone(), &request(ctx, shape, 1), Some(job.ids)).await;
        failed(ctx, job, &pre, ("prefill", None, *set)).await;
        if let Err(why) = pass::complete(&pre.done, 1) {
            m.unmeasured = Some(format!("prefill of prompt set {set}: {why}"));
            return m;
        }
    }
    let warm_tokens = WARMUP_TOKENS.min(shape.answer_tokens);
    let warm = pass::send(ctx, sets[&set_of(0)].clone(), &request(ctx, shape, warm_tokens), Some(job.ids)).await;
    failed(ctx, job, &warm, ("warmup", None, set_of(0))).await;
    if let Err(why) = pass::complete(&warm.done, warm_tokens) {
        m.unmeasured = Some(format!("warm-up pass: {why}"));
        return m;
    }
    let extra = request(ctx, shape, shape.answer_tokens);
    // The larger of the profile's rule margin and the 4 % regression guard a later `verdict --guard` may read the
    // block with: measure cannot see that flag, and a cell the guard would accept must not be voided. Verdict still
    // refuses a loss between the two from the live pair (no effect on disk; costs no new profile field).
    let margin = ctx
        .profile
        .bench
        .verdict
        .rule(&shape.id, false)
        .map(|r| r.margin())
        .unwrap_or(ctx.profile.bench.verdict.margin)
        .max(GUARD_MARGIN);
    let mut kept = timed_attempt(ctx, job, &sets, &extra).await;
    let mut retried = false;
    let (mut void, mut kind) = (None, None);
    if kept.unmeasured.is_none() {
        let reasons = disturbance(&kept, margin);
        if !reasons.is_empty() {
            retried = true;
            let second = timed_attempt(ctx, job, &sets, &extra).await;
            match second.unmeasured.as_ref() {
                Some(why) => {
                    kind = Some(VoidKind::RetryUnmeasured);
                    void = Some(format!(
                        "the retry could not be measured ({why}); the first attempt's {}",
                        reasons.join("; ")
                    ));
                }
                // Two attempts in different prefix regimes cannot say which one the shape is in.
                None if second.prefix.cache_off != kept.prefix.cache_off => {
                    kind = Some(VoidKind::PrefixRegimeMismatch);
                    void = Some(format!(
                        "prefix_miss (one attempt read no cached prefix and the other did; the first attempt's {})",
                        reasons.join("; ")
                    ));
                }
                None => {
                    let (sb, ss) = attempt_score(&second);
                    let (kb, ks) = attempt_score(&kept);
                    if sb < kb || (sb == kb && ss < ks) {
                        kept = second;
                    }
                    let kept_reasons = disturbance(&kept, margin);
                    if !kept_reasons.is_empty() {
                        // The first one left, in `attempt_score`'s order.
                        kind = Some(match attempt_score(&kept).0 {
                            (true, _) => VoidKind::PrefixMiss,
                            (_, true) => VoidKind::BunchedFrames,
                            _ => VoidKind::StallCost,
                        });
                        void =
                            Some(format!("after a retry the better attempt still shows {}", kept_reasons.join("; ")));
                    }
                }
            }
        }
    }
    m.prompt_tokens_p50 = median(&kept.prompt_tokens);
    raw.extend(kept.raw);
    notes.extend(kept.notes);
    if kept.prefix.missed > 0 {
        let why = if kept.prefix.cache_off {
            "prefix cache off or every prompt evicted: the timed passes include prefill".to_string()
        } else {
            format!(
                "{EVICTION_NOTE}, so their TTFT includes one (every prompt set of a shape must fit the KV cache \
                 together: fewer passes or a shorter context)"
            )
        };
        notes.push(format!(
            "{}: {} of {} timed request(s) left over 10 % of the prompt and more than {CACHE_PAGE_TOKENS} tokens (a \
             cache page) uncached: {why}",
            shape.id, kept.prefix.missed, kept.prefix.timed
        ));
    }
    m.passes = kept.passes;
    m.counters = kept.counters;
    m.summary = kept.summary;
    m.flags = kept.flags;
    m.unmeasured = kept.unmeasured;
    m.retried = retried;
    (m.void, m.void_kind) = (void, kind);
    m.prefix = Some(kept.prefix);
    // Timed passes that stopped after at least one completed keep those passes' numbers, void: evidence short of the
    // shape's passes is never a pass. A time budget that ran out says nothing of the host: that stays unmeasured.
    let done: Vec<&PassStats> = m.passes.iter().filter_map(|p| p.stats.as_ref()).collect();
    if !done.is_empty()
        && ctx.client.deadline.left().is_ok()
        && let Some(why) = m.unmeasured.take()
    {
        m.void = Some(format!("partial: {} of {} timed passes ({why})", done.len(), shape.passes));
        (m.summary, m.void_kind) = (Some(summarize(&done)), Some(VoidKind::Partial));
    }
    m
}

/// Extract first-token top-k logprobs from a completion as `kl::Alt` entries.
pub(super) fn first_token_alts(c: &crate::http::Completion) -> Vec<crate::kl::Alt> {
    let Some(first) = c.logprobs.as_ref().and_then(|v| v.first()) else {
        return Vec::new();
    };
    if !first.top.is_empty() {
        return first
            .top
            .iter()
            .map(|(tok, lp)| crate::kl::Alt { id: None, text: Some(tok.clone()), logprob: *lp })
            .collect();
    }
    first
        .logprob
        .map(|lp| vec![crate::kl::Alt { id: None, text: Some(first.token.clone()), logprob: lp }])
        .unwrap_or_default()
}

/// Build a non-streaming 1-token greedy request with top-k logprobs for a warm-append injection.
pub(super) fn append_request(ctx: &Ctx, shape: &ShapeConfig, top_k: u32) -> Map<String, Value> {
    let mut r = request(ctx, shape, 1);
    r.insert("stream".into(), Value::Bool(false));
    r.insert("temperature".into(), json!(0.0));
    r.insert("logprobs".into(), Value::Bool(true));
    r.insert("top_logprobs".into(), json!(top_k));
    r.remove("stream_options");
    r
}

/// Executes a `kind: warm_append_contention` shape: holds `c` concurrent cached decode streams while injecting
/// repeated warm-append prefill requests, measuring append TTFT and background decode pace across ALL observed reps
/// (median) and gating correctness via first-token top-k logprob KL against the idle reference.
pub(super) async fn measure_warm_append_contention(
    ctx: &Ctx,
    job: &Job<'_>,
    mut m: MeasuredShape,
    units: usize,
    notes: &mut Vec<String>,
) -> MeasuredShape {
    use tokio_util::sync::CancellationToken;

    let (shape, opts) = (job.shape, job.opts);
    let c = shape.concurrency as usize;
    let append_tokens = shape.append_tokens.unwrap_or(256);
    let append_reps = shape.append_reps.unwrap_or(3);
    let max_kl_limit = shape.max_kl.unwrap_or(0.05);
    let top_k = shape.top_logprobs.unwrap_or(5);
    let strata = Strata::new(job.dataset);

    let bg_prompts: Vec<Value> = (0..c)
        .map(|i| {
            let question = strata.nth(i).expect("a dataset holds prompts");
            prompt(shape.content, units, &tag(&opts.seed, prompt_block(opts), &shape.id, 0, i), question)
        })
        .collect();
    let append_base_tag = tag(&opts.seed, prompt_block(opts), &shape.id, 1, 0);
    let append_base_text = match shape.content {
        ContentKind::Prose => filler(units, &append_base_tag),
        ContentKind::Code => code_text(units, &append_base_tag),
    };
    let append_units =
        ((append_tokens as f64) * (units as f64) / (shape.context_tokens.max(1) as f64)).ceil().max(1.0) as usize;
    // Distinct suffixes per (pass, rep) so neither an earlier pass nor the idle reference pre-caches a timed append.
    let append_prompts: Vec<Vec<Value>> = (0..shape.passes)
        .map(|p| {
            (0..append_reps)
                .map(|r| {
                    let suffix_tag = tag(&opts.seed, prompt_block(opts), &shape.id, 2 + p, r);
                    let suffix = match shape.content {
                        ContentKind::Prose => filler(append_units, &suffix_tag),
                        ContentKind::Code => code_text(append_units, &suffix_tag),
                    };
                    json!([{"role": "user", "content": format!("{append_base_text}\n\n{suffix}")}])
                })
                .collect()
        })
        .collect();

    let mut digest = Sha256::new();
    digest.update(serde_json::to_vec(&bg_prompts).unwrap_or_default());
    digest.update(serde_json::to_vec(&append_prompts).unwrap_or_default());
    m.prompts_sha256 = format!("sha256:{}", hex::encode(digest.finalize()));

    // Prefill background decode prompts and the shared warm-append base prefix (never the timed suffixes).
    let pre_bg = pass::send(ctx, bg_prompts.clone(), &request(ctx, shape, 1), Some(job.ids)).await;
    if let Err(why) = pass::complete(&pre_bg.done, 1) {
        m.unmeasured = Some(format!("prefill of background prompts: {why}"));
        return m;
    }
    let base_prompt = json!([{"role": "user", "content": append_base_text}]);
    if let Err(e) = ctx.client.chat(base_prompt, request(ctx, shape, 1)).await {
        m.unmeasured = Some(format!("prefill of warm-append base prefix: {e}"));
        return m;
    }

    let app_req = append_request(ctx, shape, top_k);
    let bg_req = request(ctx, shape, shape.answer_tokens.saturating_mul(8).max(256));
    let mut all_ttfts = Vec::new();
    let mut all_bg_paces = Vec::new();
    let mut all_bg_ratios = Vec::new();
    let mut all_kls = Vec::new();
    let mut contention_tops: Vec<(usize, usize, Vec<crate::kl::Alt>)> = Vec::new();
    let mut pace_unit = "steps/s".to_string();
    let mut prompt_tokens = Vec::new();

    for (p, pass_prompts) in append_prompts.iter().enumerate() {
        let pass_started = pass::unix_now();
        let stop = CancellationToken::new();
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let mut handles = Vec::with_capacity(c);
        for bg in &bg_prompts {
            let client = ctx.client.clone();
            let prompt = bg.clone();
            let req = bg_req.clone();
            let opts_bg =
                crate::http::SendOpts { stop: Some(stop.clone()), first: Some(tx.clone()), ..Default::default() };
            handles.push(tokio::spawn(async move { client.chat_opts(prompt, req, opts_bg).await }));
        }
        drop(tx);
        // Wait for all c background streams to emit their first token.
        let mut started_count = 0usize;
        let wait_limit = std::time::Duration::from_secs(60);
        let _ = tokio::time::timeout(wait_limit, async {
            while rx.recv().await.is_some() {
                started_count += 1;
                if started_count >= c {
                    break;
                }
            }
        })
        .await;
        if started_count < c {
            stop.cancel();
            for h in handles {
                let _ = h.await;
            }
            m.unmeasured = Some(format!("pass {p}: only {started_count} of {c} background decode streams started"));
            return m;
        }
        // Brief steady baseline decode window before injecting warm appends.
        tokio::time::sleep(std::time::Duration::from_millis(250)).await;

        let mut rep_windows: Vec<(f64, f64, f64)> = Vec::with_capacity(append_reps);
        for (r, ap) in pass_prompts.iter().enumerate() {
            match ctx.client.chat(ap.clone(), app_req.clone()).await {
                Ok(comp) => {
                    let ttft = comp.ttft_s.unwrap_or(comp.wall_s);
                    let w0 = comp.t_submit;
                    let w1 = comp.t_submit + comp.wall_s.max(1e-6);
                    if let Some(pt) = comp.prompt_tokens() {
                        prompt_tokens.push(pt as f64);
                    }
                    contention_tops.push((p, r, first_token_alts(&comp)));
                    rep_windows.push((w0, w1, ttft));
                }
                Err(e) => {
                    notes.push(format!("{}: pass {p} append rep {r} failed ({e})", shape.id));
                }
            }
        }
        stop.cancel();
        let mut bg_done = Vec::with_capacity(c);
        for h in handles {
            if let Ok(Ok(comp)) = h.await {
                bg_done.push(comp);
            }
        }
        let pass_ended = pass::unix_now();
        if rep_windows.is_empty() || bg_done.is_empty() {
            m.passes.push(PassRecord {
                index: p,
                started_unix_s: round3(pass_started),
                ended_unix_s: round3(pass_ended),
                stats: None,
                unmeasured: Some("no warm-append rep or background stream completed".into()),
            });
            m.unmeasured = Some(format!("pass {p}: no warm-append rep or background stream completed"));
            return m;
        }

        let first_w0 = rep_windows[0].0;
        let mut pass_ttfts = Vec::with_capacity(rep_windows.len());
        let mut pass_paces = Vec::with_capacity(rep_windows.len());
        let pass_steps: u64 = bg_done.iter().map(|d| d.step_times.len() as u64).sum();
        for &(w0, w1, ttft) in &rep_windows {
            pass_ttfts.push(ttft);
            all_ttfts.push(ttft);
            let mut stream_paces = Vec::new();
            let mut stream_ratios = Vec::new();
            for d in &bg_done {
                let first_t = d.step_times.first().copied().unwrap_or(first_w0);
                let (b_steps, b_toks) =
                    cliff::contention::pace(&d.step_times, &d.step_tokens, first_t + 0.05, first_w0);
                let (m_steps, m_toks) = cliff::contention::pace(&d.step_times, &d.step_tokens, w0, w1);
                let (base, mixed) = match (b_toks, m_toks) {
                    (Some(b), Some(mx)) => {
                        pace_unit = "tok/s".into();
                        (Some(b), Some(mx))
                    }
                    _ => (b_steps, m_steps.or(Some(0.0))),
                };
                if let Some(mx) = mixed {
                    stream_paces.push(mx);
                }
                if let (Some(b), Some(mx)) = (base, mixed)
                    && b > 0.0
                {
                    stream_ratios.push(mx / b);
                }
            }
            if let Some(mp) = median(&stream_paces) {
                pass_paces.push(mp);
                all_bg_paces.push(mp);
            }
            if let Some(mr) = median(&stream_ratios) {
                all_bg_ratios.push(mr);
            }
        }
        let p_ttft = median(&pass_ttfts).unwrap_or(0.0);
        let p_pace = median(&pass_paces).unwrap_or(0.0);
        let step_ms = if p_pace > 0.0 { 1000.0 / p_pace } else { 0.0 };
        let stats = PassStats {
            window_s: round6(pass_ended - pass_started),
            gaps: rep_windows.len() as u32,
            step_ms: round6(step_ms),
            step_ms_p50: round6(step_ms),
            stalls: 0,
            step_ms_ex_stalls: round6(step_ms),
            clocks: 1,
            missing_frames: 0.0,
            double_gaps: 0.0,
            lone_gaps: Some(rep_windows.len() as u32),
            bunched: 0.0,
            tokens_per_step: 1.0,
            tokens_per_step_exact: false,
            decode_tok_s_p50: round6(p_pace),
            decode_in_window: true,
            decode_aggregate_tok_s: Some(round6(p_pace * bg_done.len() as f64)),
            tail_share: 0.0,
            ttft_s_p50: round6(p_ttft),
            gen_tokens: pass_steps,
            frames: pass_steps as u32,
            stream_steps: pass_steps.max(1),
        };
        m.passes.push(PassRecord {
            index: p,
            started_unix_s: round3(pass_started),
            ended_unix_s: round3(pass_ended),
            stats: Some(stats),
            unmeasured: None,
        });
    }

    // Idle reference runs AFTER timed passes so the timed suffixes are never pre-cached before contention.
    for (p, r, got) in &contention_tops {
        match ctx.client.chat(append_prompts[*p][*r].clone(), app_req.clone()).await {
            Ok(comp) => {
                let ref_tops = first_token_alts(&comp);
                if let Some(kl_val) = crate::kl::position_kl(&ref_tops, got, top_k as usize) {
                    all_kls.push(kl_val);
                }
            }
            Err(e) => {
                m.unmeasured = Some(format!("idle reference for pass {p} append rep {r}: {e}"));
                return m;
            }
        }
    }

    let append_ttft_s_p50 = round6(median(&all_ttfts).unwrap_or(0.0));
    let bg_decode_pace_p50 = round6(median(&all_bg_paces).unwrap_or(0.0));
    let bg_pace_ratio_p50 = median(&all_bg_ratios).map(round6);
    let max_kl = all_kls.iter().copied().reduce(f64::max).map(round6);
    let mean_kl = mean(&all_kls).map(round6);
    let kl_checked = all_kls.len();
    let kl_expected = !contention_tops.is_empty();
    let kl_ok = if kl_checked == 0 {
        if kl_expected {
            m.void = Some("kl_unverified (idle reference returned no comparable logprobs)".into());
            notes
                .push(format!("{}: warm-append first-token KL unverified (no comparable logprobs returned)", shape.id));
            false
        } else {
            notes.push(format!("{}: warm-append first-token KL skipped (server returned no logprobs)", shape.id));
            true
        }
    } else {
        max_kl.is_some_and(|k| k <= max_kl_limit)
    };
    if !kl_ok && kl_checked > 0 {
        let mk = max_kl.unwrap_or(0.0);
        m.void = Some(format!("kl_breach (max KL {mk:.4} nats > {max_kl_limit:.4} nats across {kl_checked} reps)"));
        notes.push(format!(
            "{}: warm-append first-token KL breached tolerance: max {mk:.4} nats > {max_kl_limit:.4} nats",
            shape.id
        ));
    }
    m.prompt_tokens_p50 = median(&prompt_tokens);
    let done: Vec<&PassStats> = m.passes.iter().filter_map(|p| p.stats.as_ref()).collect();
    if !done.is_empty() {
        let mut s = summarize(&done);
        s.ttft_s_p50 = append_ttft_s_p50;
        s.decode_tok_s = bg_decode_pace_p50;
        m.summary = Some(s);
    }
    m.contention = Some(ContentionSummary {
        reps: all_ttfts.len(),
        append_ttft_s_p50,
        bg_decode_pace_p50,
        bg_pace_ratio_p50,
        bg_pace_unit: pace_unit,
        max_kl,
        mean_kl,
        max_kl_limit,
        kl_checked,
        kl_ok,
    });
    m
}

/// One run of a shape's timed passes: the records, raw frames, counters and summary, with the notes describing them.
pub(super) struct Attempt {
    passes: Vec<PassRecord>,
    raw: Vec<RawStream>,
    prompt_tokens: Vec<f64>,
    prefix: PrefixCheck,
    counters: Option<CounterCheck>,
    summary: Option<ShapeSummary>,
    flags: Vec<String>,
    notes: Vec<String>,
    unmeasured: Option<String>,
}

/// Runs the shape's timed passes once over its prompt sets. The retry calls it again on the same sets and requests.
pub(super) async fn timed_attempt(
    ctx: &Ctx,
    job: &Job<'_>,
    sets: &BTreeMap<usize, Vec<Value>>,
    extra: &Map<String, Value>,
) -> Attempt {
    let (shape, opts) = (job.shape, job.opts);
    let c = shape.concurrency as usize;
    let set_of = |p: usize| match opts.class {
        ChangeClass::Identical | ChangeClass::Kernel => 0,
        ChangeClass::Numerics => p,
    };
    let mut passes: Vec<PassRecord> = Vec::new();
    let mut raw = Vec::new();
    let mut notes = Vec::new();
    let mut check = job.counters_on.then_some(CounterCheck {
        usage_tokens: 0,
        generated_tokens: Some(0.0),
        frame_gaps: 0,
        stream_steps: 0,
        outputs: Some(0.0),
    });
    let mut prompt_tokens = Vec::new();
    let mut prefix = PrefixCheck::default();
    // Timed requests the cache served nothing of: with every one of them cold, the server serves no prefix.
    let mut cold = 0;
    let mut unmeasured = None;
    let mut clean_step_ms: Vec<f64> = Vec::with_capacity(shape.passes);
    for p in 0..shape.passes {
        let set = set_of(p);
        let before = match check {
            Some(_) => Some(telemetry::scrape(ctx).await),
            None => None,
        };
        let sent = pass::send(ctx, sets[&set].clone(), extra, Some(job.ids)).await;
        let after = match before {
            Some(_) => Some(telemetry::scrape(ctx).await),
            None => None,
        };
        failed(ctx, job, &sent, ("timed", Some(p), set)).await;
        raw.extend(raw_streams(&shape.id, p, &sent));
        let mut record = PassRecord {
            index: p,
            started_unix_s: round3(sent.started_unix_s),
            ended_unix_s: round3(sent.ended_unix_s),
            stats: None,
            unmeasured: None,
        };
        match pass::analyze(&sent.done, shape.answer_tokens, ctx.profile.bench.skip_steps, shape.concurrency) {
            Ok(stats) => {
                tally(&mut check, before.zip(after), &sent, &stats, &shape.id, &mut notes);
                let ok: Vec<_> = sent.done.iter().flatten().collect();
                prompt_tokens.extend(ok.iter().filter_map(|c| c.prompt_tokens()).map(|n| n as f64));
                let pass_missed = ok.iter().filter(|c| runner::cache_missed_past(c, CACHE_PAGE_TOKENS)).count();
                prefix.timed += ok.len();
                prefix.missed += pass_missed;
                prefix.unreported +=
                    ok.iter().filter(|c| c.cached_tokens().is_none() || c.prompt_tokens().is_none()).count();
                cold += ok.iter().filter(|c| c.cached_tokens() == Some(0)).count();
                let pass_clean =
                    pass_missed == 0 && stats.bunched <= BUNCHED_SHARE && stats.stalls == 0 && stats.step_ms > 0.0;
                if pass_clean {
                    clean_step_ms.push(stats.step_ms);
                }
                record.stats = Some(stats);
                passes.push(record);
                // Adaptive pass stopping is only valid when every pass shares the exact same prompts (Identical/Kernel);
                // under ChangeClass::Numerics each pass uses a distinct prompt set hashed into `prompts_sha256`, and
                // we require >= 3 clean passes so n=2 noise cannot prematurely freeze a block.
                if let Some(t_rse) = opts.target_rse
                    && opts.class != ChangeClass::Numerics
                    && p + 1 < shape.passes
                    && clean_step_ms.len() == p + 1
                    && let Some(got) = crate::stats::rse_met(&clean_step_ms, t_rse, 3)
                {
                    notes.push(format!(
                        "{}: adaptive stop after {}/{} passes (step_ms RSE {:.2}% <= {:.2}%)",
                        shape.id,
                        p + 1,
                        shape.passes,
                        got * 100.0,
                        t_rse * 100.0
                    ));
                    break;
                }
            }
            Err(why) => {
                record.unmeasured = Some(why.clone());
                passes.push(record);
                unmeasured = Some(format!("pass {p}: {why}"));
                break;
            }
        }
    }
    let measured: Vec<&PassStats> = passes.iter().filter_map(|p| p.stats.as_ref()).collect();
    let skip = ctx.profile.bench.skip_steps as u64;
    if let Some((p, share, window, steps)) = short_window(&measured, c, skip) {
        notes.push(format!(
            "{}: short steady window: in pass {p} all {c} streams decoded together for {window} of the {steps} \
             decode steps each stream had after its first {skip} ({:.0} %), under {:.0} %: the first streams ended \
             soon after the last one started, so the window measured little of the shape's load; raise its \
             answer_tokens",
            shape.id,
            share * 100.0,
            STEADY_MIN_SHARE * 100.0
        ));
    }
    let mut flags = Vec::new();
    if measured.iter().any(|s| s.bunched > BUNCHED_SHARE) {
        flags.push(FLAG_BUNCHED.into());
    }
    if let Some(k) = check.as_ref().filter(|k| k.stream_steps > 0) {
        let usage = k.usage_tokens as f64;
        let steps = k.stream_steps as f64;
        if k.generated_tokens.is_some_and(|g| (g - usage).abs() > (0.005 * usage).max(1.0)) {
            flags.push(FLAG_COUNTERS.into());
        }
        // Read on its own: a token counter that disagrees does not make merged frames steps. At least one step per
        // pass for every stream: a clock rebuilt from delivered frames may misplace one.
        let slack = (0.01 * steps).max((c * measured.len()) as f64);
        if k.outputs.is_some_and(|o| o - steps > slack) {
            flags.push(FLAG_MERGED.into());
        }
    }
    if frames_skipped(&measured) {
        flags.push(FLAG_SKIPPED.into());
    }
    if let Some(n) = measured.iter().map(|s| s.clocks).max().filter(|n| *n > 1) {
        notes.push(format!(
            "{}: the streams' frames fell on up to {n} separate step clocks (interleaved batches, or several \
             replicas), so a frame a stream skipped is counted only against streams on its own clock",
            shape.id
        ));
    }
    // Every request read nothing from the cache: the server serves no cached prefix here, a regime of its own rather
    // than an eviction. A request that read part of its prefix is a miss or a hit, never this regime.
    prefix.cache_off = prefix.timed > 0 && cold == prefix.timed;
    let summary = unmeasured.is_none().then(|| summarize(&measured));
    Attempt { passes, raw, prompt_tokens, prefix, counters: check, summary, flags, notes, unmeasured }
}

/// Why an attempt must be retried: a timed request that missed its prefilled prefix (it prefilled beside the others;
/// every request reading 0 cached tokens is `cache_off`, a regime `verdict` matches), bunched frames, or a stall cost
/// `ln(step_ms / step_ms_ex_stalls)` past `margin` (the larger of the shape's rule margin and the guard's 4 %, so a
/// cell a `--guard` verdict accepts is not voided).
pub(super) fn disturbance(a: &Attempt, margin: f64) -> Vec<String> {
    if a.unmeasured.is_some() {
        return Vec::new();
    }
    let mut out = Vec::new();
    if a.prefix.partial_miss() {
        out.push(format!(
            "prefix_miss ({} of {} timed request(s) missed their prefilled prefix)",
            a.prefix.missed, a.prefix.timed
        ));
    }
    if a.flags.iter().any(|f| f == FLAG_BUNCHED) {
        out.push("bunched_frames".to_string());
    }
    if let Some(s) = &a.summary
        && s.step_ms > 0.0
        && s.step_ms_ex_stalls > 0.0
    {
        let cost = (s.step_ms / s.step_ms_ex_stalls).ln();
        if cost > margin {
            out.push(format!("stall cost {:.2} % above the {:.2} % margin", cost * 100.0, margin * 100.0));
        }
    }
    out
}

/// How good an attempt is: no partial prefix miss first, then no bunched frames, then a lower stall cost. A tie keeps
/// the first attempt.
pub(super) fn attempt_score(a: &Attempt) -> ((bool, bool), f64) {
    let disturbed = (a.prefix.partial_miss(), a.flags.iter().any(|f| f == FLAG_BUNCHED));
    let stall = a
        .summary
        .as_ref()
        .and_then(|s| (s.step_ms > 0.0 && s.step_ms_ex_stalls > 0.0).then(|| (s.step_ms / s.step_ms_ex_stalls).ln()))
        .unwrap_or(0.0);
    (disturbed, stall)
}

/// The pass whose steady window held the smallest share of a stream's decode steps past its first `skip` (which no
/// window holds), when that share is under [`STEADY_MIN_SHARE`]: (pass, share, window steps, those steps per stream).
/// Window steps are per step clock.
pub(super) fn short_window(measured: &[&PassStats], c: usize, skip: u64) -> Option<(usize, f64, u64, u64)> {
    measured
        .iter()
        .enumerate()
        .filter(|(_, s)| s.stream_steps > 0)
        .map(|(p, s)| {
            let window = u64::from(s.gaps) / u64::from(s.clocks.max(1));
            let steps = (s.stream_steps / c.max(1) as u64).saturating_sub(skip);
            (p, window as f64 / steps.max(1) as f64, window, steps)
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .filter(|w| w.1 < STEADY_MIN_SHARE)
}

/// Over [`DOUBLE_SHARE`] of the one-stream step gaps nearest twice the median, pooled over the shape's passes: a
/// single pass's share is a few gaps, which a loaded host's late wakes can supply.
pub(super) fn frames_skipped(measured: &[&PassStats]) -> bool {
    pooled_double_share(measured.iter().copied()).is_some_and(|share| share > DOUBLE_SHARE)
}

/// Adds one pass's counter growth and client totals; a failed scrape ends the check for the shape.
pub(super) fn tally(
    check: &mut Option<CounterCheck>,
    scrapes: Option<(Result<telemetry::Samples, String>, Result<telemetry::Samples, String>)>,
    sent: &Sent,
    stats: &PassStats,
    shape: &str,
    notes: &mut Vec<String>,
) {
    let (Some(k), Some(scrapes)) = (check.as_mut(), scrapes) else { return };
    let (b, a) = match scrapes {
        (Ok(b), Ok(a)) => (telemetry::EngineCounts::of(&b), telemetry::EngineCounts::of(&a)),
        (Err(e), _) | (_, Err(e)) => {
            notes.push(format!("{shape}: engine counters not read ({e}); frames checked by timing only"));
            *check = None;
            return;
        }
    };
    let grow = |sum: Option<f64>, b: Option<f64>, a: Option<f64>| Some(sum? + (a? - b?));
    k.generated_tokens = grow(k.generated_tokens, b.generated, a.generated);
    k.outputs = grow(k.outputs, b.outputs, a.outputs);
    k.stream_steps += stats.stream_steps;
    for c in sent.done.iter().flatten() {
        k.usage_tokens += c.gen_tokens().unwrap_or(0);
        k.frame_gaps += c.step_times.len().saturating_sub(1) as u64;
    }
}

/// Means over the passes, and how much they spread.
pub(super) fn summarize(s: &[&PassStats]) -> ShapeSummary {
    let col = |f: fn(&PassStats) -> f64| s.iter().map(|x| f(x)).collect::<Vec<f64>>();
    let avg = |f: fn(&PassStats) -> f64| round3(mean(&col(f)).unwrap_or(0.0));
    let (step, decode) = (col(|x| x.step_ms), col(|x| x.decode_tok_s_p50));
    let aggregates: Vec<f64> = s.iter().filter_map(|x| x.decode_aggregate_tok_s).collect();
    let share = |f: fn(&PassStats) -> f64| round6(mean(&col(f)).unwrap_or(0.0));
    ShapeSummary {
        passes: s.len(),
        step_ms: avg(|x| x.step_ms),
        step_ms_cv: cv(&step).map(round6),
        step_ms_ex_stalls: avg(|x| x.step_ms_ex_stalls),
        stalls: s.iter().map(|x| x.stalls).sum(),
        missing_frames: share(|x| x.missing_frames),
        double_gaps: share(|x| x.double_gaps),
        tokens_per_step: avg(|x| x.tokens_per_step),
        tokens_per_step_exact: s.iter().all(|x| x.tokens_per_step_exact),
        decode_tok_s: avg(|x| x.decode_tok_s_p50),
        decode_tok_s_cv: cv(&decode).map(round6),
        decode_in_window: s.iter().all(|x| x.decode_in_window),
        decode_aggregate_tok_s: mean(&aggregates).map(round3),
        tail_share: share(|x| x.tail_share),
        ttft_s_p50: round3(median(&col(|x| x.ttft_s_p50)).unwrap_or(0.0)),
    }
}

pub(super) fn raw_streams<'a>(shape: &'a str, pass: usize, sent: &'a Sent) -> impl Iterator<Item = RawStream> + 'a {
    sent.done.iter().enumerate().map(move |(stream, r)| {
        let mut row = RawStream {
            shape: shape.into(),
            pass,
            stream,
            pass_started_unix_s: round3(sent.started_unix_s),
            submit_s: None,
            frames_s: Vec::new(),
            step_tokens: Vec::new(),
            gen_tokens: None,
            error: None,
        };
        match r {
            Ok(c) => {
                row.submit_s = Some(round6(c.t_submit - sent.t0));
                row.frames_s = c.step_times.iter().map(|t| round6(t - sent.t0)).collect();
                row.step_tokens = c.step_tokens.clone();
                row.gen_tokens = c.gen_tokens();
            }
            Err(e) => row.error = Some(e.to_string()),
        }
        row
    })
}

/// sha256 of a value with every object's keys sorted, so key order in a profile never changes it.
pub(crate) fn sha256_json<T: Serialize>(v: &T) -> String {
    fn canonical(v: Value) -> Value {
        match v {
            Value::Object(o) => {
                let mut entries: Vec<(String, Value)> = o.into_iter().collect();
                entries.sort_by(|a, b| a.0.cmp(&b.0));
                Value::Object(entries.into_iter().map(|(k, v)| (k, canonical(v))).collect())
            }
            Value::Array(a) => Value::Array(a.into_iter().map(canonical).collect()),
            other => other,
        }
    }
    let text = canonical(serde_json::to_value(v).unwrap_or_default()).to_string();
    format!("sha256:{}", hex::encode(Sha256::digest(text.as_bytes())))
}
