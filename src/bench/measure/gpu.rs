use super::*;

/// Why the block's power caps or throttling went unchecked, if they did: `verdict` refuses such a block unless told to
/// waive GPU state, so `measure` says so when it happens.
pub(super) fn unchecked_gpus(
    ctx: &Ctx,
    before: &[(GpuInfo, GpuState)],
    after: &[(GpuInfo, GpuState)],
) -> Option<String> {
    let all = || before.iter().chain(after).map(|(_, s)| s);
    let why = if !ctx.profile.telemetry.nvidia_smi {
        "telemetry.nvidia_smi is off"
    } else if before.is_empty() || after.is_empty() {
        "nvidia-smi gave no GPU state"
    } else if all().any(|s| s.power_limit_w.is_none()) {
        "a GPU reported no power limit"
    } else if all().any(|s| s.throttle_reasons.is_none()) {
        return Some(
            "GPU throttling not checked (a GPU reported no throttle reasons): verdict refuses this block \
                     unless --waive-gpu-state"
                .into(),
        );
    } else {
        return None;
    };
    Some(format!(
        "GPU power limits not checked ({why}): the block's power caps and throttling are unknown, and verdict refuses \
         it unless --waive-gpu-state"
    ))
}

/// Each GPU's identity and state when the profile enables nvidia-smi (through its command prefix); none otherwise.
pub(super) async fn gpu_state(ctx: &Ctx, when: &str, notes: &mut Vec<String>) -> Vec<(GpuInfo, GpuState)> {
    if !ctx.profile.telemetry.nvidia_smi {
        return Vec::new();
    }
    let out = telemetry::command(ctx, &["nvidia-smi", GPU_STATE_QUERY, SMI_CSV]).await;
    let mut gpus = match out.and_then(|o| parse_gpu_state(&o)) {
        Ok(g) => g,
        Err(e) => {
            notes.push(format!("GPU state {when} the block not recorded ({e})"));
            return Vec::new();
        }
    };
    let link = telemetry::command(ctx, &["nvidia-smi", GPU_LINK_QUERY, SMI_CSV]).await;
    if let Err(e) = link.and_then(|o| add_links(&mut gpus, &o)) {
        notes.push(format!("GPU identity, driver and PCIe link {when} the block not recorded ({e})"));
    }
    gpus
}

/// Adds the second query's fields to the GPUs of the first, joined by GPU index (never by row order); a malformed
/// answer, or one that lists other GPUs, changes nothing.
pub(super) fn add_links(gpus: &mut [(GpuInfo, GpuState)], csv: &str) -> Result<(), String> {
    let rows = csv
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let f: Vec<Option<&str>> = l.split(',').map(telemetry::smi_value).collect();
            let [index, fields @ ..] = <[Option<&str>; 7]>::try_from(f)
                .map_err(|f| format!("unexpected nvidia-smi row ({} fields)", f.len()))?;
            let index = index.and_then(|i| i.parse::<u32>().ok()).ok_or("unexpected nvidia-smi index")?;
            Ok((index, fields))
        })
        .collect::<Result<BTreeMap<u32, [Option<&str>; 6]>, String>>()?;
    if rows.len() != gpus.len() || gpus.iter().any(|(_, s)| !rows.contains_key(&s.index)) {
        let listed = |i: &mut dyn Iterator<Item = u32>| i.map(|x| x.to_string()).collect::<Vec<_>>().join(", ");
        return Err(format!(
            "nvidia-smi listed GPUs [{}] here and [{}] in the state query",
            listed(&mut rows.keys().copied()),
            listed(&mut gpus.iter().map(|(_, s)| s.index))
        ));
    }
    let text = |v: Option<&str>| v.map(str::to_string);
    let num = |v: Option<&str>| v?.parse().ok();
    for (info, state) in gpus.iter_mut() {
        let [uuid, bus, driver, pstate, link_gen, width] = rows[&state.index];
        (info.uuid, info.pci_bus_id, state.driver, state.pstate) = (text(uuid), text(bus), text(driver), text(pstate));
        (state.pcie_gen, state.pcie_width) = (num(link_gen), num(width));
    }
    Ok(())
}

pub(super) fn parse_gpu_state(csv: &str) -> Result<Vec<(GpuInfo, GpuState)>, String> {
    csv.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.split(',').map(str::trim).collect();
            let &[index, name, vram, limit, draw, temp, sm, mem, throttle] = &f[..] else {
                return Err(format!("unexpected nvidia-smi row ({} fields)", f.len()));
            };
            let num = |s: &str| telemetry::smi_value(s)?.parse::<f64>().ok().filter(|x| x.is_finite());
            let info = GpuInfo {
                name: name.into(),
                vram_mib: num(vram).ok_or_else(|| format!("unexpected nvidia-smi memory.total {vram:?}"))? as u64,
                power_limit_w: num(limit),
                ..Default::default()
            };
            let state = GpuState {
                index: index.parse().map_err(|_| format!("unexpected nvidia-smi index {index:?}"))?,
                power_limit_w: num(limit),
                power_draw_w: num(draw),
                temperature_c: num(temp),
                sm_clock_mhz: num(sm),
                mem_clock_mhz: num(mem),
                throttle_reasons: telemetry::smi_value(throttle).map(str::to_string),
                ..Default::default()
            };
            Ok((info, state))
        })
        .collect()
}

/// One line per shape: its pass means and spread, its flags, or why it was not measured; then what the columns mean.
pub fn terminal(b: &Block) -> String {
    let mut out = format!(
        "{:<16} {:>4} {:>5} {:>9} {:>6} {:>9} {:>6} {:>7} {:>8} {:>9} {:>10} {:>6} {:>7}  flags\n",
        "shape",
        "conc",
        "pass",
        "step ms",
        "cv %",
        "ex-stall",
        "stalls",
        "miss %",
        "tok/step",
        "decode",
        "decode agg",
        "tail %",
        "ttft s"
    );
    for m in &b.shapes {
        let s = &m.shape;
        match &m.summary {
            Some(x) => {
                let pct = |v: Option<f64>| v.map_or_else(|| "—".to_string(), |v| format!("{:.2}", v * 100.0));
                let agg = x.decode_aggregate_tok_s.map_or_else(|| "—".to_string(), |v| format!("{v:.1}"));
                let star = |exact: bool| if exact { "" } else { "*" };
                let tps = format!("{:.3}{}", x.tokens_per_step, star(x.tokens_per_step_exact));
                let decode = format!("{:.1}{}", x.decode_tok_s, star(x.decode_in_window));
                let missing = match s.concurrency {
                    1 => format!("{:.2}~", x.double_gaps * 100.0),
                    _ => format!("{:.2}", x.missing_frames * 100.0),
                };
                let flags = if m.flags.is_empty() { "-".to_string() } else { m.flags.join(",") };
                out.push_str(&format!(
                    "{:<16} {:>4} {:>5} {:>9.3} {:>6} {:>9.3} {:>6} {:>7} {:>8} {:>9} {:>10} {:>6.2} {:>7.3}  {flags}\n",
                    s.id,
                    s.concurrency,
                    x.passes,
                    x.step_ms,
                    pct(x.step_ms_cv),
                    x.step_ms_ex_stalls,
                    x.stalls,
                    missing,
                    tps,
                    decode,
                    agg,
                    x.tail_share * 100.0,
                    x.ttft_s_p50
                ));
            }
            None => out.push_str(&format!(
                "{:<16} {:>4}  unmeasured: {}\n",
                s.id,
                s.concurrency,
                m.unmeasured.as_deref().unwrap_or("no reason recorded")
            )),
        }
        if m.retried {
            out.push_str(&format!("{}: retried once, the better attempt kept\n", s.id));
        }
        if let Some(why) = &m.void {
            out.push_str(&format!("{}: VOID: {why}\n", s.id));
        }
        if let Some(ct) = &m.contention {
            let ratio = ct.bg_pace_ratio_p50.map_or_else(|| "—".to_string(), |r| format!("{r:.2}x"));
            let kl = match (ct.mean_kl, ct.max_kl) {
                (Some(mean_k), Some(max_k)) => {
                    format!(
                        "kl mean={mean_k:.4} max={max_k:.4} (limit {:.4}, {})",
                        ct.max_kl_limit,
                        if ct.kl_ok { "ok" } else { "BREACH" }
                    )
                }
                _ => "kl unchecked".to_string(),
            };
            out.push_str(&format!(
                "{}: contention ({} reps): append_ttft_p50={:.3}s, bg_pace_p50={:.1} {} ({ratio}), {kl}\n",
                s.id, ct.reps, ct.append_ttft_s_p50, ct.bg_decode_pace_p50, ct.bg_pace_unit
            ));
        }
        if let Some(p) = &m.profile {
            let mut parts = Vec::new();
            if let Some(ms) = p.step_ms {
                parts.push(format!("step_ms={ms:.3}"));
            }
            let mut bs: Vec<(&String, &f64)> = p.buckets.iter().collect();
            bs.sort_by(|a, b| b.1.total_cmp(a.1));
            for (k, v) in bs.into_iter().take(4) {
                parts.push(format!("{k}={v:.3}ms"));
            }
            if !parts.is_empty() {
                out.push_str(&format!("{}: profile: {}\n", s.id, parts.join(", ")));
            }
        }
    }
    if let Some(t) = &b.telemetry {
        let mut parts = Vec::new();
        if let Some(ms) = t.step_ms {
            let src = t.step_metric.as_deref().unwrap_or("metrics");
            parts.push(format!("step_ms={ms:.3} ({src})"));
        }
        if let Some(acc) = t.accepted_per_step {
            parts.push(format!("accepted/step={acc:.3}"));
        }
        if let Some(kv) = t.kv_cache_usage {
            parts.push(format!("kv={:.1}%", kv * 100.0));
        }
        if let Some(p) = t.preemptions {
            parts.push(format!("preemptions={p:.0}"));
        }
        if !parts.is_empty() {
            out.push_str(&format!("telemetry: {}\n", parts.join(", ")));
        }
    }
    out.push_str(
        "means over passes; step ms: the steady window (all streams decoding) over its engine steps, rebuilt from every \
         stream's frames, ex-stall without step gaps over 3x the median; miss %: stream-steps without a frame (text \
         held back), ~ at one stream: gaps of about two steps (a skipped frame or a slow step); decode: per-stream \
         tokens inside the window over its time, median per pass; decode agg: the sum over the concurrent streams; \
         tail %: decode time outside the window; * from whole requests (no usage on every frame): tokens over each \
         stream's steps, decode (n-1)/(t_last-t_first) over each stream, tail included. A flagged shape is decided on \
         decode, never on step time.\n",
    );
    out
}
