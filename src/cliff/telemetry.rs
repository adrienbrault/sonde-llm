//! N16: server and GPU health around the cliff probes. Prometheus counters (vLLM names) are read before and
//! after, so preemptions and prefix reuse are attributed to this run; nvidia-smi and the kernel log are read only
//! when the profile asks, optionally through a command prefix (e.g. a remote shell) for a server elsewhere. VRAM is
//! also sampled while N14's deep prefill runs, where a card ran short although it recovered by the end.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use crate::check::{Ctx, row};
use crate::schema::{Findings, Status};

const PREEMPTIONS: &[&str] = &["vllm:num_preemptions_total", "vllm:num_preemptions", "sglang:num_retracted_reqs"];
const PREFIX_HITS: &[&str] = &[
    "vllm:prefix_cache_hits_total",
    "vllm:gpu_prefix_cache_hits_total",
    "sglang:cached_tokens_total",
    "llamacpp:prompt_tokens_cached_total",
];
const PREFIX_QUERIES: &[&str] = &[
    "vllm:prefix_cache_queries_total",
    "vllm:gpu_prefix_cache_queries_total",
    "sglang:prompt_tokens_total",
    "llamacpp:prompt_tokens_total",
];
const KV_USAGE: &[&str] =
    &["vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc", "sglang:token_usage", "llamacpp:kv_cache_usage_ratio"];
/// Requests the server finished: their growth proves the exposition belongs to the server the probes loaded.
const REQUESTS: &[&str] = &[
    "vllm:request_success_total",
    "vllm:prompt_tokens_total",
    "sglang:num_requests_total",
    "sglang:prompt_tokens_total",
    "llamacpp:prompt_tokens_total",
    "llamacpp:tokens_predicted_total",
];

/// Tokens the engine generated, to reconcile with the summed usage of a measured pass.
const GENERATED: &[&str] =
    &["vllm:generation_tokens_total", "sglang:generation_tokens_total", "llamacpp:tokens_predicted_total"];
/// Per-request engine outputs after each request's first (one inter-token latency observation each): with nothing
/// merged on the way, one per client frame gap.
const OUTPUTS: &[&str] = &[
    "vllm:inter_token_latency_seconds_count",
    "vllm:time_per_output_token_seconds_count",
    "sglang:time_per_output_token_seconds_count",
];
/// When the serving process started (prometheus_client's process collector): one value per boot.
const PROCESS_START: &[&str] = &["process_start_time_seconds"];
/// Duration histogram `(sum, count)` pairs for engine step / inter-token time, in preference order.
const STEP_DURATION_PAIRS: &[(&str, &str)] = &[
    ("vllm:engine_step_duration_seconds_sum", "vllm:engine_step_duration_seconds_count"),
    ("vllm:step_duration_seconds_sum", "vllm:step_duration_seconds_count"),
    ("vllm:iteration_duration_seconds_sum", "vllm:iteration_duration_seconds_count"),
    ("engine_step_duration_seconds_sum", "engine_step_duration_seconds_count"),
    ("vllm:inter_token_latency_seconds_sum", "vllm:inter_token_latency_seconds_count"),
    ("vllm:time_per_output_token_seconds_sum", "vllm:time_per_output_token_seconds_count"),
    ("sglang:time_per_output_token_seconds_sum", "sglang:time_per_output_token_seconds_count"),
];
/// Speculative decoding `(accepted_tokens, draft_steps)` counter pairs, in preference order.
const SPEC_ACCEPTED_PAIRS: &[(&str, &str)] = &[
    ("vllm:spec_decode_num_accepted_tokens_total", "vllm:spec_decode_num_drafts_total"),
    ("vllm:spec_decode_num_accepted_tokens", "vllm:spec_decode_num_drafts"),
    ("spec_decode_accepted_tokens_total", "spec_decode_steps_total"),
];

const NVIDIA_QUERY: &str = "index,name,memory.total,memory.free,ecc.errors.uncorrected.volatile.total,power.limit,clocks_throttle_reasons.active";

/// Per-metric sums over all label sets, except the KV-cache usage gauge: its highest value (one fraction per engine,
/// so a sum over data-parallel engines would pass 100 %).
pub type Samples = BTreeMap<String, f64>;

#[derive(Debug, Clone, PartialEq)]
pub struct Gpu {
    pub index: u32,
    pub name: String,
    pub total_mib: u64,
    pub free_mib: u64,
    /// None when the board does not report ECC.
    pub ecc_uncorrected: Option<u64>,
}

pub struct Snapshot {
    /// Seconds since the Unix epoch, for the kernel-log window.
    pub epoch_s: i64,
    pub metrics: Result<Samples, String>,
    pub gpus: Option<Result<Vec<Gpu>, String>>,
    /// The host's memory, with telemetry.host_memory.
    pub host: Option<Result<HostMemory, String>>,
}

/// The host's available RAM, swap (from /proc/meminfo, MiB), and cumulative swap-in page counter (`pswpin` from
/// /proc/vmstat when readable on Linux).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostMemory {
    pub available_mib: u64,
    pub swap_total_mib: u64,
    pub swap_free_mib: u64,
    pub pswpin: Option<u64>,
}

impl HostMemory {
    pub fn swap_used_mib(&self) -> u64 {
        self.swap_total_mib.saturating_sub(self.swap_free_mib)
    }
}

/// MemAvailable, SwapTotal, SwapFree (kB lines from /proc/meminfo) and optional `pswpin` page counter (from
/// /proc/vmstat concatenated in the same read).
pub fn parse_meminfo(text: &str) -> Result<HostMemory, String> {
    let kib = |key: &str| {
        text.lines()
            .find_map(|l| l.strip_prefix(key)?.strip_prefix(':')?.split_whitespace().next()?.parse::<u64>().ok())
            .ok_or_else(|| format!("/proc/meminfo has no {key}"))
    };
    let pswpin = text.lines().find_map(|l| l.strip_prefix("pswpin ")?.split_whitespace().next()?.parse::<u64>().ok());
    Ok(HostMemory {
        available_mib: kib("MemAvailable")? / 1024,
        swap_total_mib: kib("SwapTotal")? / 1024,
        swap_free_mib: kib("SwapFree")? / 1024,
        pswpin,
    })
}

/// Parses macOS `vm_stat` output together with total physical RAM (`sysctl -n hw.memsize`, in bytes) into
/// `(total_mib, free_mib)` where `free_mib` sums free + inactive + speculative + purgeable pages (reclaimable memory).
pub fn parse_vm_stat(text: &str, total_bytes: u64) -> Result<(u64, u64), String> {
    if total_bytes == 0 {
        return Err("hw.memsize reported 0 bytes".into());
    }
    let page_size = text
        .lines()
        .next()
        .and_then(|l| l.split("page size of ").nth(1))
        .and_then(|s| s.split_whitespace().next())
        .and_then(|n| n.parse::<u64>().ok())
        .unwrap_or(16384);
    let pages = |label: &str| -> u64 {
        text.lines().find_map(|l| l.strip_prefix(label)?.trim().trim_end_matches('.').parse::<u64>().ok()).unwrap_or(0)
    };
    let free = pages("Pages free:");
    let inactive = pages("Pages inactive:");
    let speculative = pages("Pages speculative:");
    let purgeable = pages("Pages purgeable:");
    let active = pages("Pages active:");
    let wired = pages("Pages wired down:");
    let avail_pages = free.saturating_add(inactive).saturating_add(speculative).saturating_add(purgeable);
    if avail_pages == 0 && active == 0 && wired == 0 {
        return Err("vm_stat output held no recognised page counters".into());
    }
    let total_mib = total_bytes / (1024 * 1024);
    let free_mib = (avail_pages.saturating_mul(page_size) / (1024 * 1024)).min(total_mib);
    Ok((total_mib, free_mib))
}

/// Parses `memory_pressure -Q` output (`System-wide memory free percentage: 82%`).
pub fn parse_memory_pressure_pct(text: &str) -> Option<u32> {
    text.lines().find_map(|l| {
        let rest = l.split("free percentage:").nth(1)?;
        rest.trim().trim_end_matches('%').trim().parse::<u32>().ok().filter(|p| *p <= 100)
    })
}

/// Parses `"gpu-core-count" = 40` from `ioreg -r -c AGXAccelerator -d 1`.
pub fn parse_ioreg_gpu_cores(text: &str) -> Option<u32> {
    let idx = text.find("\"gpu-core-count\"")?;
    let after = &text[idx + "\"gpu-core-count\"".len()..];
    let after_eq = after.split_once('=')?.1.trim_start();
    let digits: String = after_eq.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse::<u32>().ok().filter(|n| *n > 0)
}

/// Parses `sysctl vm.swapusage` (`total = 2048.00M  used = 935.38M  free = 1112.62M`) into `(total_mib, free_mib)`.
pub fn parse_macos_swapusage(text: &str) -> Option<(u64, u64)> {
    let parse_sz = |key: &str| -> Option<u64> {
        let after = text.split(key).nth(1)?;
        let tok = after.trim_start().strip_prefix('=')?.split_whitespace().next()?;
        let (num_str, scale) = if let Some(n) = tok.strip_suffix('G') {
            (n, 1024.0)
        } else if let Some(n) = tok.strip_suffix('M') {
            (n, 1.0)
        } else if let Some(n) = tok.strip_suffix('K') {
            (n, 1.0 / 1024.0)
        } else {
            (tok, 1.0)
        };
        let v = num_str.parse::<f64>().ok()?;
        (v.is_finite() && v >= 0.0).then_some((v * scale).round() as u64)
    };
    Some((parse_sz("total")?, parse_sz("free")?))
}

/// Per-metric sums (the KV-cache usage gauge: the highest value) over the label sets that belong to `model`. A
/// gateway can answer `/metrics` for another backend, so samples labelled with another `model_name` never count, and
/// an exposition whose labelled samples all name other models is an error rather than an empty (healthy-looking)
/// result.
pub fn parse_metrics(text: &str, model: &str) -> Result<Samples, String> {
    let scrape = prometheus_parse::Scrape::parse(text.lines().map(|l| Ok(l.to_string()))).map_err(|e| e.to_string())?;
    let mut out = Samples::new();
    let mut others = std::collections::BTreeSet::new();
    let mut ours = false;
    for s in scrape.samples {
        let v = match s.value {
            prometheus_parse::Value::Counter(v)
            | prometheus_parse::Value::Gauge(v)
            | prometheus_parse::Value::Untyped(v) => v,
            _ => continue,
        };
        match s.labels.get("model_name") {
            Some(m) if m != model => {
                others.insert(m.to_string());
                continue;
            }
            Some(_) => ours = true,
            None => {}
        }
        let peak = KV_USAGE.contains(&s.metric.as_str());
        out.entry(s.metric).and_modify(|t| *t = if peak { t.max(v) } else { *t + v }).or_insert(v);
    }
    if !ours && !others.is_empty() {
        let names = others.into_iter().collect::<Vec<_>>().join(", ");
        return Err(format!(
            "the metrics describe other models ({names}), not {model}: point telemetry.metrics_url at this server"
        ));
    }
    Ok(out)
}

fn first_of(s: &Samples, names: &[&str]) -> Option<f64> {
    names.iter().find_map(|n| s.get(*n).copied())
}

/// The server's KV-cache usage as a fraction (vLLM's `*_usage_perc` gauges hold 0 to 1); None when not exported or
/// not a fraction.
pub(crate) fn kv_usage(s: &Samples) -> Option<f64> {
    first_of(s, KV_USAGE).filter(|k| (0.0..=1.0).contains(k))
}

/// The server's preemption counter; None when not exported.
pub(crate) fn preemption_count(s: &Samples) -> Option<f64> {
    first_of(s, PREEMPTIONS)
}

/// A field nvidia-smi filled in, or None for its non-values: bracketed (`[N/A]`, `[Not Supported]`, `[Unknown Error]`,
/// …), a bare `N/A`, or empty.
pub(crate) fn smi_value(field: &str) -> Option<&str> {
    let f = field.trim();
    (!f.is_empty() && !f.starts_with('[') && f != "N/A").then_some(f)
}

pub fn parse_nvidia_smi(csv: &str) -> Result<Vec<Gpu>, String> {
    let num = |s: &str| smi_value(s)?.parse::<f64>().ok();
    csv.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.split(',').map(str::trim).collect();
            if f.len() < 5 {
                return Err(format!("unexpected nvidia-smi row ({} fields)", f.len()));
            }
            Ok(Gpu {
                index: f[0].parse().map_err(|_| "unexpected nvidia-smi index".to_string())?,
                name: f[1].to_string(),
                total_mib: num(f[2]).unwrap_or(0.0) as u64,
                free_mib: num(f[3]).unwrap_or(0.0) as u64,
                ecc_uncorrected: num(f[4]).map(|v| v as u64),
            })
        })
        .collect()
}

/// NVIDIA Xid lines in a kernel log excerpt.
pub fn xid_lines(log: &str) -> Vec<String> {
    log.lines().filter(|l| l.contains("NVRM: Xid")).map(|l| l.trim().chars().take(160).collect()).collect()
}

pub(crate) async fn command(ctx: &Ctx, argv: &[&str]) -> Result<String, String> {
    let prefix = &ctx.profile.telemetry.command_prefix;
    let full: Vec<String> = prefix.iter().cloned().chain(argv.iter().map(|s| s.to_string())).collect();
    let mut cmd = tokio::process::Command::new(&full[0]);
    cmd.args(&full[1..]).kill_on_drop(true).stdin(std::process::Stdio::null());
    let out = tokio::time::timeout(Duration::from_secs(20), cmd.output())
        .await
        .map_err(|_| format!("{} timed out", argv[0]))?
        .map_err(|e| format!("{} could not start: {e}", full[0]))?;
    if !out.status.success() {
        return Err(format!("{} exited with {}", argv[0], out.status));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn metrics_model(ctx: &Ctx) -> &str {
    ctx.profile.telemetry.metrics_model.as_deref().unwrap_or(&ctx.client.model)
}

pub(crate) fn metrics_url(ctx: &Ctx) -> String {
    ctx.profile.telemetry.metrics_url.clone().unwrap_or_else(|| format!("{}/metrics", ctx.client.root))
}

/// Cached static macOS hardware metadata (`hw.memsize`, brand string, GPU core count) so 1 Hz polling avoids
/// spawning three invariant subprocesses every second.
struct AppleStaticInfo {
    total_bytes: u64,
    name: String,
    gpu_cores: Option<u32>,
}

static APPLE_STATIC: tokio::sync::OnceCell<AppleStaticInfo> = tokio::sync::OnceCell::const_new();

async fn apple_static_info(ctx: &Ctx) -> Result<&'static AppleStaticInfo, String> {
    APPLE_STATIC
        .get_or_try_init(|| async {
            let mem_str = command(ctx, &["sysctl", "-n", "hw.memsize"]).await?;
            let total_bytes: u64 = mem_str.trim().parse().map_err(|_| format!("unexpected hw.memsize: {mem_str:?}"))?;
            let brand = command(ctx, &["sysctl", "-n", "machdep.cpu.brand_string"])
                .await
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "Apple Silicon Unified Memory".into());
            let gpu_cores = command(ctx, &["ioreg", "-r", "-c", "AGXAccelerator", "-d", "1"])
                .await
                .ok()
                .and_then(|t| parse_ioreg_gpu_cores(&t));
            let name = match gpu_cores {
                Some(c) => format!("{brand} ({c}-core GPU, unified)"),
                None => format!("{brand} (unified)"),
            };
            Ok(AppleStaticInfo { total_bytes, name, gpu_cores })
        })
        .await
}

async fn apple_silicon_gpu(ctx: &Ctx) -> Result<(Gpu, Option<u32>, Option<u32>), String> {
    let info = apple_static_info(ctx).await?;
    let vm = command(ctx, &["vm_stat"]).await?;
    let (total_mib, free_mib) = parse_vm_stat(&vm, info.total_bytes)?;
    let pressure_pct = command(ctx, &["memory_pressure", "-Q"]).await.ok().and_then(|t| parse_memory_pressure_pct(&t));
    Ok((
        Gpu { index: 0, name: info.name.clone(), total_mib, free_mib, ecc_uncorrected: None },
        pressure_pct,
        info.gpu_cores,
    ))
}

async fn apple_silicon_host_memory(ctx: &Ctx) -> Result<HostMemory, String> {
    let info = apple_static_info(ctx).await?;
    let vm = command(ctx, &["vm_stat"]).await?;
    let (_, available_mib) = parse_vm_stat(&vm, info.total_bytes)?;
    let (swap_total_mib, swap_free_mib) =
        command(ctx, &["sysctl", "vm.swapusage"]).await.ok().and_then(|t| parse_macos_swapusage(&t)).unwrap_or((0, 0));
    Ok(HostMemory { available_mib, swap_total_mib, swap_free_mib, pswpin: None })
}

/// Parses `rocm-smi --showproductname --showmeminfo vram --csv` into live GPU memory rows.
pub fn parse_rocm_smi_vram_csv(csv: &str) -> Result<Vec<Gpu>, String> {
    let mut lines = csv.lines().map(str::trim).filter(|l| !l.is_empty());
    let header = lines.next().ok_or_else(|| "empty rocm-smi CSV".to_string())?;
    let cols: Vec<String> = header.split(',').map(|h| h.trim().to_ascii_lowercase()).collect();
    let col = |needles: &[&str]| cols.iter().position(|h| needles.iter().any(|n| h.contains(n)));
    let name_col = col(&["card series", "card model", "product name"]);
    let total_col = col(&["vram total memory"]);
    let used_col = col(&["vram total used memory", "vram used memory"]);
    let Some(total_i) = total_col else {
        return Err("rocm-smi CSV missing VRAM total column".into());
    };
    let mut out = Vec::new();
    for (idx, line) in lines.enumerate() {
        let f: Vec<&str> = line.split(',').map(str::trim).collect();
        if f.len() < 2 || !f[0].to_ascii_lowercase().starts_with("card") {
            continue;
        }
        let index =
            f[0].to_ascii_lowercase().strip_prefix("card").and_then(|s| s.parse::<u32>().ok()).unwrap_or(idx as u32);
        let name = name_col
            .and_then(|i| f.get(i))
            .copied()
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("n/a"))
            .unwrap_or("AMD GPU")
            .to_string();
        let total_b = f.get(total_i).and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
        let used_b = used_col.and_then(|i| f.get(i)).and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
        let total_mib = (total_b / (1024.0 * 1024.0)).round().max(0.0) as u64;
        let used_mib = (used_b / (1024.0 * 1024.0)).round().max(0.0) as u64;
        let free_mib = total_mib.saturating_sub(used_mib);
        out.push(Gpu { index, name, total_mib, free_mib, ecc_uncorrected: None });
    }
    if out.is_empty() {
        return Err("rocm-smi CSV listed no GPUs".into());
    }
    Ok(out)
}

async fn rocm_gpus(ctx: &Ctx) -> Result<Vec<Gpu>, String> {
    let out = command(ctx, &["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--csv"]).await?;
    parse_rocm_smi_vram_csv(&out)
}

async fn gpus(ctx: &Ctx) -> Result<Vec<Gpu>, String> {
    if cfg!(target_os = "macos") && ctx.profile.telemetry.command_prefix.is_empty() {
        return apple_silicon_gpu(ctx).await.map(|(g, _, _)| vec![g]);
    }
    let q = format!("--query-gpu={NVIDIA_QUERY}");
    match command(ctx, &["nvidia-smi", &q, "--format=csv,noheader,nounits"]).await.and_then(|o| parse_nvidia_smi(&o)) {
        Ok(g) if !g.is_empty() => Ok(g),
        Err(e) => match rocm_gpus(ctx).await {
            Ok(g) => Ok(g),
            Err(_) => Err(e),
        },
        other => other,
    }
}

type GpuReading = (Vec<Gpu>, bool, Option<u32>, Option<u32>);

async fn sample_gpu_reading(ctx: &Ctx) -> Result<GpuReading, String> {
    if cfg!(target_os = "macos") && ctx.profile.telemetry.command_prefix.is_empty() {
        return apple_silicon_gpu(ctx).await.map(|(g, p, cores)| (vec![g], true, p, cores));
    }
    let q = format!("--query-gpu={NVIDIA_QUERY}");
    match command(ctx, &["nvidia-smi", &q, "--format=csv,noheader,nounits"]).await.and_then(|o| parse_nvidia_smi(&o)) {
        Ok(g) if !g.is_empty() => Ok((g, false, None, None)),
        Ok(_) => Err("nvidia-smi listed no GPUs".into()),
        Err(e) => match rocm_gpus(ctx).await {
            Ok(g) => Ok((g, false, None, None)),
            Err(_) => Err(e),
        },
    }
}

async fn host_memory(ctx: &Ctx) -> Result<HostMemory, String> {
    if cfg!(target_os = "macos") && ctx.profile.telemetry.command_prefix.is_empty() {
        return apple_silicon_host_memory(ctx).await;
    }
    // Read /proc/meminfo and /proc/vmstat in one round-trip so `pswpin` can distinguish benign post-reboot cold
    // swap-out (0 swap-ins, ample RAM free) from real swap thrashing; fall back to /proc/meminfo alone if needed.
    match command(ctx, &["cat", "/proc/meminfo", "/proc/vmstat"]).await {
        Ok(t) => parse_meminfo(&t),
        Err(_) => command(ctx, &["cat", "/proc/meminfo"]).await.and_then(|t| parse_meminfo(&t)),
    }
}

pub async fn snapshot(ctx: &Ctx) -> Snapshot {
    let epoch_s = chrono::Utc::now().timestamp();
    let metrics = match ctx.client.get_url(&metrics_url(ctx)).await {
        Ok((200, Value::String(text))) => parse_metrics(&text, metrics_model(ctx)),
        Ok((200, _)) => Err("metrics endpoint returned JSON, not Prometheus text".into()),
        Ok((status, _)) => Err(format!("metrics endpoint returned HTTP {status}")),
        Err(e) => Err(e.to_string()),
    };
    let gpus = if ctx.profile.telemetry.nvidia_smi { Some(gpus(ctx).await) } else { None };
    let host = if ctx.profile.telemetry.host_memory { Some(host_memory(ctx).await) } else { None };
    Snapshot { epoch_s, metrics, gpus, host }
}

/// Snapshot for `bench --sample-vram`: always probes GPUs (NVIDIA or Apple Silicon unified memory) and host memory
/// regardless of whether the profile declared `telemetry.nvidia_smi`.
pub async fn snapshot_vram(ctx: &Ctx) -> Snapshot {
    let epoch_s = chrono::Utc::now().timestamp();
    Snapshot {
        epoch_s,
        metrics: Err("not read".into()),
        gpus: Some(gpus(ctx).await),
        host: Some(host_memory(ctx).await),
    }
}

/// Time between the starts of two VRAM samples.
const SAMPLE_EVERY: Duration = Duration::from_secs(1);

/// What the VRAM sampler read: usable samples, each GPU's lowest free MiB over them, and failed reads.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Sampled {
    pub samples: usize,
    pub min_free_mib: BTreeMap<u32, u64>,
    pub total_mib: BTreeMap<u32, u64>,
    pub unified: bool,
    pub min_free_pressure_pct: Option<u32>,
    pub gpu_cores: Option<u32>,
    pub errors: usize,
    pub last_error: Option<String>,
}

impl Sampled {
    fn record_reading(&mut self, read: Result<GpuReading, String>) {
        match read {
            Ok((gpus, unified, pressure, cores)) if !gpus.is_empty() => {
                self.samples += 1;
                self.unified |= unified;
                if let Some(p) = pressure {
                    self.min_free_pressure_pct = Some(self.min_free_pressure_pct.map_or(p, |cur| cur.min(p)));
                }
                if self.gpu_cores.is_none() {
                    self.gpu_cores = cores;
                }
                for g in gpus {
                    // Unified-memory NVIDIA GPUs (GB10/Grace Hopper/Jetson) report [N/A] -> total_mib=0; skip fake 0 MiB free.
                    if g.total_mib > 0 {
                        let m = self.min_free_mib.entry(g.index).or_insert(g.free_mib);
                        *m = (*m).min(g.free_mib);
                        self.total_mib.entry(g.index).or_insert(g.total_mib);
                    }
                }
            }
            Ok(_) => (self.errors, self.last_error) = (self.errors + 1, Some("nvidia-smi listed no GPUs".into())),
            Err(e) => (self.errors, self.last_error) = (self.errors + 1, Some(e)),
        }
    }
}

/// Reads nvidia-smi (or Apple Silicon unified memory on macOS) about once a second on a task of its own while the
/// deep prefill runs: a slow command only yields fewer samples, and stopping abandons a read in flight, so sampling
/// never delays a probe.
#[derive(Debug, Clone, Default)]
pub struct Sampler {
    stop: CancellationToken,
    task: Arc<Mutex<Option<tokio::task::JoinHandle<()>>>>,
    sampled: Arc<Mutex<Sampled>>,
    force: bool,
}

impl Sampler {
    /// A sampler that runs even when `profile.telemetry.nvidia_smi` is false (used by `bench --sample-vram`).
    pub fn forced() -> Self {
        Sampler { force: true, ..Default::default() }
    }

    /// Starts sampling when the profile asks for nvidia-smi (or when forced); a second start, or one after `stop`,
    /// does nothing.
    pub fn start(&self, ctx: &Ctx) {
        let Ok(mut task) = self.task.lock() else { return };
        if (!self.force && !ctx.profile.telemetry.nvidia_smi) || task.is_some() || self.stop.is_cancelled() {
            return;
        }
        let (ctx, stop, sampled) = (ctx.clone(), self.stop.clone(), self.sampled.clone());
        *task = Some(tokio::spawn(async move {
            loop {
                let started = tokio::time::Instant::now();
                let read = tokio::select! {
                    biased;
                    _ = stop.cancelled() => break,
                    read = sample_gpu_reading(&ctx) => read,
                };
                if let Ok(mut s) = sampled.lock() {
                    s.record_reading(read);
                }
                let every = SAMPLE_EVERY.mul_f64(super::time_scale());
                tokio::select! {
                    biased;
                    _ = stop.cancelled() => break,
                    _ = tokio::time::sleep(every.saturating_sub(started.elapsed())) => {}
                }
            }
        }));
    }

    /// Ends sampling at once: a read in flight is dropped (its process killed), never waited for.
    pub async fn stop(&self) {
        self.stop.cancel();
        let task = self.task.lock().ok().and_then(|mut t| t.take());
        if let Some(t) = task {
            let _ = t.await;
        }
    }

    pub fn sampled(&self) -> Sampled {
        self.sampled.lock().map(|s| s.clone()).unwrap_or_default()
    }
}

/// Builds a [`crate::bench::receipt::MemoryTelemetry`] summary from before/after GPU readings and the active sampler.
pub async fn memory_telemetry(
    ctx: &Ctx,
    before: &Snapshot,
    sampler: &Sampler,
) -> Option<crate::bench::receipt::MemoryTelemetry> {
    let sampled = sampler.sampled();
    let after_read = sample_gpu_reading(ctx).await.ok();
    let before_gpus = before.gpus.as_ref().and_then(|r| r.as_ref().ok());
    let after_gpus = after_read.as_ref().map(|(g, _, _, _)| g.as_slice());
    let unified = sampled.unified
        || after_read.as_ref().is_some_and(|(_, u, _, _)| *u)
        || before_gpus.is_some_and(|gs| gs.iter().any(|g| g.name.contains("unified")));
    let total_mib: u64 = if !sampled.total_mib.is_empty() {
        sampled.total_mib.values().sum()
    } else if let Some(gs) = after_gpus {
        gs.iter().map(|g| g.total_mib).sum()
    } else if let Some(gs) = before_gpus {
        gs.iter().map(|g| g.total_mib).sum()
    } else {
        0
    };
    if total_mib == 0 {
        return None;
    }
    let used_before_mib = before_gpus.map(|gs| gs.iter().map(|g| g.total_mib.saturating_sub(g.free_mib)).sum());
    let used_after_mib = after_gpus.map(|gs| gs.iter().map(|g| g.total_mib.saturating_sub(g.free_mib)).sum());
    let min_free_sampled = (!sampled.min_free_mib.is_empty()).then(|| sampled.min_free_mib.values().sum::<u64>());
    let free_before = before_gpus.map(|gs| gs.iter().map(|g| g.free_mib).sum::<u64>());
    let free_after = after_gpus.map(|gs| gs.iter().map(|g| g.free_mib).sum::<u64>());
    let min_free_mib = [min_free_sampled, free_before, free_after].into_iter().flatten().min();
    let peak_used_mib = min_free_mib.map(|f| total_mib.saturating_sub(f));
    let min_free_pressure_pct =
        [sampled.min_free_pressure_pct, after_read.as_ref().and_then(|(_, _, p, _)| *p)].into_iter().flatten().min();
    let gpu_cores = sampled.gpu_cores.or_else(|| after_read.as_ref().and_then(|(_, _, _, c)| *c));
    Some(crate::bench::receipt::MemoryTelemetry {
        unified,
        total_mib,
        used_before_mib,
        used_after_mib,
        peak_used_mib,
        min_free_mib,
        min_free_pressure_pct,
        gpu_cores,
        samples: sampled.samples,
    })
}

pub async fn run(ctx: &Ctx, before: Snapshot, vram: &Sampler, f: &mut Findings) {
    let after = snapshot(ctx).await;
    let warm = if after.metrics.is_ok() { warm_hit_rate(ctx).await } else { Err("no metrics".into()) };
    f.items.push(server_row(ctx, &before, &after, warm));
    f.items.push(gpu_row(ctx, &before, &after, &vram.sampled()).await);
    f.items.push(host_row(ctx, &before, &after));
}

/// Marker text placed in deferred N16 placeholders so `qualify` / `bench --sample-vram` can detect and replace them.
const DEFERRED_MARKER: &str = "deferred to bench deep prefill (--defer-deep-prefill)";

/// Placeholder `cliff/gpu-health` row when `cliff` deferred its cold deep prefill to `bench`.
/// Emits `Warn` (never `Pass`) when telemetry is enabled so an uncompleted deferred gate cannot be published.
pub fn deferred_gpu_row(ctx: &Ctx) -> crate::schema::Finding {
    let t = &ctx.profile.telemetry;
    let fix = "Complete VRAM sampling with `sonde-llm qualify` or `sonde-llm bench --mode qualify --sample-vram \
               --gate-report <gate.json>`.";
    if !t.nvidia_smi && !t.xid_check {
        return row(
            "cliff",
            "gpu-health",
            "N16",
            Status::Skip,
            "not requested (telemetry.nvidia_smi, telemetry.xid_check)",
            fix,
        );
    }
    row("cliff", "gpu-health", "N16", Status::Warn, DEFERRED_MARKER, fix)
}

/// Placeholder `cliff/host-memory` row when `cliff` deferred its cold deep prefill to `bench`.
pub fn deferred_host_row(ctx: &Ctx) -> crate::schema::Finding {
    let fix = "Complete host-memory sampling with `sonde-llm qualify` or `sonde-llm bench --mode qualify \
               --sample-vram --gate-report <gate.json>`.";
    if !ctx.profile.telemetry.host_memory {
        return row("cliff", "host-memory", "N16", Status::Skip, "not requested (telemetry.host_memory)", fix);
    }
    row("cliff", "host-memory", "N16", Status::Warn, DEFERRED_MARKER, fix)
}

/// Whether `f` is a deferred `cliff/gpu-health` or `cliff/host-memory` placeholder awaiting `bench --sample-vram`.
pub fn is_deferred(f: &crate::schema::Finding) -> bool {
    f.layer == "cliff" && matches!(f.id.as_str(), "gpu-health" | "host-memory") && f.detail.contains(DEFERRED_MARKER)
}

/// Completes the deferred `cliff/gpu-health` and `cliff/host-memory` rows using the `before` snapshot and the
/// `Sampler` that ran during `bench`'s deep prefill ramp.
pub async fn finish_gpu_and_host(
    ctx: &Ctx,
    before: &Snapshot,
    vram: &Sampler,
) -> (crate::schema::Finding, crate::schema::Finding) {
    let after = snapshot(ctx).await;
    let gpu = gpu_row(ctx, before, &after, &vram.sampled()).await;
    let host = host_row(ctx, before, &after);
    (gpu, host)
}

/// Minimum free host RAM (MiB) required to treat 0-swap-in swap-out as benign idle cold-page reclaim.
const IDLE_SWAPOUT_HEADROOM_MIB: u64 = 4096;
/// Upper cap (MiB) on idle cold-page swap-out before `host-memory` warns even with 0 swap-ins and ample free RAM.
const IDLE_SWAPOUT_CAP_MIB: u64 = 512;
/// Swap-in page delta (4 KiB pages = 4 MiB) that warns on active swap-in thrashing even if swap_used did not grow.
const SWAPIN_WARN_PAGES: u64 = 1024;

/// N16 on the host: RAM still available after the cliff, active swap-in paging (`pswpin`), and swap taken during it
/// within `swap_warn_mib` (default 64 MiB; `0` warns on any growth). When `swap_warn_mib` is left at default and
/// `/proc/vmstat` proves zero swap-ins (`pswpin_delta == 0`) with ample free RAM (`>= max(4 GiB, 2× floor)`), idle
/// post-reboot cold-page swap-out up to 512 MiB passes while still recording the exact MiB.
fn host_row(ctx: &Ctx, before: &Snapshot, after: &Snapshot) -> crate::schema::Finding {
    let t = &ctx.profile.telemetry;
    let fix = "Leave host RAM headroom: lower the engine's host-memory tiers or pinned buffers, or the container's \
               memory limit, so the host never swaps under load.";
    let (Some(b), Some(a)) = (&before.host, &after.host) else {
        return row("cliff", "host-memory", "N16", Status::Skip, "not requested (telemetry.host_memory)", fix);
    };
    let (b, a) = match (b, a) {
        (Ok(b), Ok(a)) => (b, a),
        (Err(e), _) | (_, Err(e)) => {
            return row("cliff", "host-memory", "N16", Status::Warn, format!("host memory unreadable: {e}"), fix);
        }
    };
    let grew = a.swap_used_mib().saturating_sub(b.swap_used_mib());
    let pswpin_delta = b.pswpin.zip(a.pswpin).map(|(b_in, a_in)| a_in.saturating_sub(b_in));
    let limit = t.swap_warn_limit();
    let headroom_mib = t
        .min_host_available_mib
        .map_or(IDLE_SWAPOUT_HEADROOM_MIB, |m| m.saturating_mul(2).max(IDLE_SWAPOUT_HEADROOM_MIB));
    let idle_cold_reclaim = t.swap_warn_mib.is_none()
        && pswpin_delta == Some(0)
        && grew <= IDLE_SWAPOUT_CAP_MIB
        && a.available_mib >= headroom_mib;
    let mut detail = format!(
        "host RAM available {} MiB before, {} MiB after; swap used {} MiB before, {} MiB after",
        b.available_mib,
        a.available_mib,
        b.swap_used_mib(),
        a.swap_used_mib()
    );
    let low = t.min_host_available_mib.filter(|m| a.available_mib < *m);
    let status = if let Some(m) = low {
        detail.push_str(&format!(" (< {m} MiB)"));
        Status::Fail
    } else if let Some(pages) = pswpin_delta.filter(|&p| p >= SWAPIN_WARN_PAGES) {
        detail.push_str(&format!("; {pages} pages swapped back in during the cliff"));
        Status::Warn
    } else if grew > limit && !idle_cold_reclaim {
        detail.push_str(&format!("; the host swapped {grew} MiB during the cliff"));
        if let Some(pages) = pswpin_delta.filter(|&p| p > 0) {
            detail.push_str(&format!(" (pswpin +{pages} pages)"));
        }
        Status::Warn
    } else {
        // Always name the MiB, so a passing receipt shows any idle swap it accepted.
        if grew > limit {
            detail.push_str(&format!(
                "; swap grew {grew} MiB during the cliff with 0 swap-ins and {} MiB RAM free (idle cold-page reclaim)",
                a.available_mib
            ));
        } else if grew > 0 {
            detail.push_str(&format!("; swap grew {grew} MiB during the cliff (within {limit} MiB)"));
        }
        Status::Pass
    };
    let mut r = row("cliff", "host-memory", "N16", status, detail, fix);
    r.metrics = Some(json!({
        "available_mib_before": b.available_mib, "available_mib_after": a.available_mib,
        "swap_used_mib_before": b.swap_used_mib(), "swap_used_mib_after": a.swap_used_mib(),
        "swap_grew_mib": grew, "swap_warn_mib": limit,
        "min_host_available_mib": t.min_host_available_mib,
        "pswpin_before": b.pswpin, "pswpin_after": a.pswpin, "pswpin_delta": pswpin_delta,
    }));
    r
}

/// The engine's generated-token and output counters, each None when not exported.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct EngineCounts {
    pub generated: Option<f64>,
    pub outputs: Option<f64>,
}

impl EngineCounts {
    pub fn of(s: &Samples) -> Self {
        EngineCounts { generated: first_of(s, GENERATED), outputs: first_of(s, OUTPUTS) }
    }
}

/// The serving process's start time, when its exposition carries one.
pub(crate) fn process_start(s: &Samples) -> Option<f64> {
    first_of(s, PROCESS_START)
}

pub(crate) async fn scrape(ctx: &Ctx) -> Result<Samples, String> {
    scrape_url(ctx, &metrics_url(ctx)).await
}

pub(crate) async fn scrape_url(ctx: &Ctx, url: &str) -> Result<Samples, String> {
    match ctx.client.get_url(url).await {
        Ok((200, Value::String(text))) => parse_metrics(&text, metrics_model(ctx)),
        Ok((status, _)) => Err(format!("metrics endpoint returned HTTP {status}")),
        Err(e) => Err(e.to_string()),
    }
}

/// Computes before/after Prometheus delta telemetry for a `measure` block. If `process_start_time_seconds` changed
/// between the two scrapes (the server restarted mid-block), counter deltas are omitted.
pub fn block_telemetry(
    url: Option<String>,
    before: &Samples,
    after: &Samples,
) -> crate::bench::receipt::BlockTelemetry {
    let kv_cache_usage = match (kv_usage(before), kv_usage(after)) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (a, b) => a.or(b),
    };
    let restarted = match (process_start(before), process_start(after)) {
        (Some(a), Some(b)) => a != b,
        _ => false,
    };
    if restarted {
        return crate::bench::receipt::BlockTelemetry { metrics_url: url, kv_cache_usage, ..Default::default() };
    }
    let delta = |name: &str| -> Option<f64> {
        let d = after.get(name).copied()? - before.get(name).copied()?;
        (d.is_finite() && d >= 0.0).then_some(d)
    };
    let mut step_ms = None;
    let mut step_metric = None;
    let mut step_count = None;
    for &(sum_name, count_name) in STEP_DURATION_PAIRS {
        if let (Some(ds), Some(dc)) = (delta(sum_name), delta(count_name))
            && dc > 0.0
        {
            step_ms = Some((ds / dc) * 1000.0);
            step_metric = Some(sum_name.strip_suffix("_sum").unwrap_or(sum_name).to_string());
            step_count = Some(dc);
            break;
        }
    }
    let mut accepted_per_step = None;
    for &(acc_name, drafts_name) in SPEC_ACCEPTED_PAIRS {
        if let (Some(da), Some(dd)) = (delta(acc_name), delta(drafts_name))
            && dd > 0.0
        {
            accepted_per_step = Some(da / dd);
            break;
        }
    }
    let preemptions = match (preemption_count(before), preemption_count(after)) {
        (Some(b), Some(a)) if a >= b => Some(a - b),
        _ => None,
    };
    crate::bench::receipt::BlockTelemetry {
        metrics_url: url,
        step_ms,
        step_metric,
        step_count,
        accepted_per_step,
        kv_cache_usage,
        preemptions,
    }
}

/// The server's preemption counter, read like N16 reads it (metrics URL, model filter); None when not exported.
pub(crate) async fn preemptions(ctx: &Ctx) -> Result<Option<f64>, String> {
    scrape(ctx).await.map(|s| preemption_count(&s))
}

/// Prefix reuse on a warm turn, as an agent's resent history sees it: one prompt twice, with the second send's
/// hits over its lookups read from the counters around it. The cliff traffic is mostly cold by design, so a rate
/// over the whole run would describe the harness, not the server.
pub(crate) async fn warm_hit_rate(ctx: &Ctx) -> Result<Option<f64>, String> {
    let p = super::prompt(1500, &format!("{}-warm", crate::workload::nonce()));
    ctx.client.chat(p.clone(), super::request(ctx, 1)).await.map_err(|e| e.to_string())?;
    let m1 = scrape(ctx).await?;
    ctx.client.chat(p, super::request(ctx, 1)).await.map_err(|e| e.to_string())?;
    let m2 = scrape(ctx).await?;
    let delta = |names: &[&str]| Some(first_of(&m2, names)? - first_of(&m1, names)?);
    Ok(match (delta(PREFIX_HITS), delta(PREFIX_QUERIES)) {
        (Some(h), Some(q)) if q > 0.0 => Some(h / q),
        _ => None,
    })
}

pub(crate) fn server_row(
    ctx: &Ctx,
    before: &Snapshot,
    after: &Snapshot,
    warm: Result<Option<f64>, String>,
) -> crate::schema::Finding {
    let t = &ctx.profile.telemetry;
    let fix = "Size KV for the recipe's concurrency (no preemption), keep prefix caching on, and export Prometheus \
               metrics at telemetry.metrics_url.";
    let (b, a) = match (&before.metrics, &after.metrics) {
        (Ok(b), Ok(a)) => (b, a),
        (Err(e), _) | (_, Err(e)) => {
            // A configured endpoint must answer; the default one is optional (SKIP without a profile).
            let status = if t.metrics_url.is_some() {
                Status::Fail
            } else if ctx.auto {
                Status::Skip
            } else {
                Status::Warn
            };
            return row(
                "cliff",
                "telemetry",
                "N16,N04",
                status,
                format!("no Prometheus metrics at {}: {e}", metrics_url(ctx)),
                fix,
            );
        }
    };
    let delta = |names: &[&str]| Some(first_of(a, names)? - first_of(b, names)?);
    let served = delta(REQUESTS);
    let preempt = delta(PREEMPTIONS);
    let hit_rate = warm.as_ref().ok().copied().flatten();
    let kv = first_of(a, KV_USAGE);
    let mut failed = Vec::new();
    let mut unknown: Vec<String> = Vec::new();
    // A same-name replica or a stale exposition reports zero preemptions without having seen the run.
    match served {
        Some(n) if n > 0.0 => {}
        Some(_) => unknown.push("the request counters did not grow: these metrics saw none of the run".into()),
        None => unknown.push("no request counter exported: cannot tell these metrics saw the run".into()),
    }
    match preempt {
        Some(p) if p < 0.0 => {
            unknown.push("the preemption counter went backwards: the server restarted mid-run".into())
        }
        Some(p) if p > t.max_preemptions as f64 => failed.push(format!("{p} preemption(s) > {}", t.max_preemptions)),
        Some(_) => {}
        None => unknown.push("no preemption counter exported".into()),
    }
    if let Some(floor) = t.cache_hit_floor {
        match &warm {
            Ok(Some(r)) if *r < floor => failed.push(format!("warm prefix hit rate {r:.3} < {floor}")),
            Ok(Some(_)) => {}
            Ok(None) => unknown.push("no prefix-cache counters exported".into()),
            Err(e) => unknown.push(format!("warm-turn probe failed: {e}")),
        }
    }
    let detail = format!(
        "preemptions during the run: {}; warm-turn prefix hit rate {}; KV usage after {}",
        preempt.map_or("unknown".into(), |p| p.to_string()),
        hit_rate.map_or("unknown".into(), |r| format!("{r:.3}")),
        kv.map_or("unknown".into(), |k| format!("{:.1} %", k * 100.0)),
    );
    let status = if !failed.is_empty() {
        Status::Fail
    } else if !unknown.is_empty() {
        Status::Warn
    } else {
        Status::Pass
    };
    let detail = match (failed.is_empty(), unknown.is_empty()) {
        (true, true) => detail,
        _ => format!("{detail}; {}", failed.iter().chain(&unknown).map(String::as_str).collect::<Vec<_>>().join("; ")),
    };
    let mut r = row("cliff", "telemetry", "N16,N04", status, detail, fix);
    r.metrics =
        Some(json!({"preemptions": preempt, "prefix_hit_rate": hit_rate, "kv_usage": kv, "requests_counted": served,
               "metrics_url": metrics_url(ctx), "metrics_model": metrics_model(ctx)}));
    r
}

async fn gpu_row(ctx: &Ctx, before: &Snapshot, after: &Snapshot, sampled: &Sampled) -> crate::schema::Finding {
    let t = &ctx.profile.telemetry;
    let fix = "Free VRAM headroom (lower gpu-memory-utilization), replace or reseat a board reporting ECC errors, and \
               investigate Xid events before trusting results.";
    if !t.nvidia_smi && !t.xid_check {
        return row(
            "cliff",
            "gpu-health",
            "N16",
            Status::Skip,
            "not requested (telemetry.nvidia_smi, telemetry.xid_check)",
            fix,
        );
    }
    let mut failed = Vec::new();
    let mut unknown = Vec::new();
    let mut no_ecc: Vec<u32> = Vec::new();
    let mut gpus_json = Value::Null;
    if let (Some(b), Some(a)) = (&before.gpus, &after.gpus) {
        match (b, a) {
            (Ok(b), Ok(a)) => {
                let (seen_b, seen_a): (Vec<u32>, Vec<u32>) =
                    (b.iter().map(|g| g.index).collect(), a.iter().map(|g| g.index).collect());
                if seen_a.is_empty() {
                    unknown.push("nvidia-smi listed no GPUs".into());
                } else if seen_a != seen_b {
                    failed.push(format!("GPUs {seen_b:?} before the run, {seen_a:?} after: a board dropped out"));
                }
                for g in a {
                    // Unified-memory GPUs (GB10/Grace Hopper/Jetson) report [N/A] VRAM (total_mib == 0); do not
                    // false-fail them against discrete VRAM free floors.
                    if g.total_mib > 0 && g.free_mib < t.min_free_mib {
                        failed.push(format!("GPU {} free {} MiB < {}", g.index, g.free_mib, t.min_free_mib));
                    }
                    // Volatile counters reset at boot: any uncorrected error since then disqualifies the board.
                    match g.ecc_uncorrected {
                        Some(n) if n > 0 => {
                            failed.push(format!("GPU {} reports {n} uncorrected ECC error(s)", g.index))
                        }
                        Some(_) => {}
                        None => no_ecc.push(g.index),
                    }
                }
                gpus_json = json!(a.iter().map(|g| json!({"index": g.index, "name": g.name, "total_mib": g.total_mib, "free_mib": g.free_mib, "ecc_uncorrected": g.ecc_uncorrected})).collect::<Vec<_>>());
            }
            (Err(e), _) | (_, Err(e)) => unknown.push(format!("nvidia-smi: {e}")),
        }
    }
    // The deep prefill is where a card ran short: its minimum counts besides the reading after the run, and no
    // sample at all is missing coverage, never a pass on the after-snapshot alone.
    let mut sampled_line = None;
    if t.nvidia_smi {
        if sampled.samples == 0 {
            let why = sampled.last_error.as_ref().map_or(String::new(), |e| format!(" (last error: {e})"));
            unknown.push(format!("VRAM not sampled during the deep prefill: no nvidia-smi reading completed{why}"));
        }
        for (index, free) in &sampled.min_free_mib {
            if *free < t.min_free_mib {
                failed
                    .push(format!("GPU {index} free fell to {free} MiB < {} during the deep prefill", t.min_free_mib));
            }
        }
        let mins: Vec<String> = sampled.min_free_mib.iter().map(|(i, m)| format!("GPU {i} {m} MiB")).collect();
        if !mins.is_empty() {
            sampled_line = Some(format!(
                "lowest VRAM free over {} sample(s) during the deep prefill: {}",
                sampled.samples,
                mins.join(", ")
            ));
        }
    }
    let mut xids = Vec::new();
    if t.xid_check {
        let since = format!("@{}", before.epoch_s);
        // The kernel log is never empty since boot: an empty read means no access, not a clean log.
        let readable = command(ctx, &["journalctl", "-k", "-n", "1", "-q", "--no-pager"]).await;
        match readable {
            Ok(line) if !line.trim().is_empty() => {
                match command(ctx, &["journalctl", "-k", "--no-pager", "-o", "short-iso", "--since", &since]).await {
                    Ok(log) => xids = xid_lines(&log),
                    Err(e) => unknown.push(format!("kernel log: {e}")),
                }
            }
            Ok(_) => unknown.push("kernel log unreadable (empty journal: no access?)".into()),
            Err(e) => unknown.push(format!("kernel log: {e}")),
        }
        if !xids.is_empty() {
            failed.push(format!("{} Xid event(s)", xids.len()));
        }
    }
    let status = if !failed.is_empty() {
        Status::Fail
    } else if !unknown.is_empty() {
        Status::Warn
    } else {
        Status::Pass
    };
    let detail = if failed.is_empty() && unknown.is_empty() {
        // Say only what was read: a board without ECC reporting and an unread kernel log are not "clean".
        let mut parts = Vec::new();
        if t.nvidia_smi {
            parts.push(format!(
                "VRAM free >= {} MiB on every GPU during the deep prefill and after the run, same GPUs after",
                t.min_free_mib
            ));
            parts.push(if no_ecc.is_empty() {
                "no uncorrected ECC errors".into()
            } else {
                format!("ECC not reported by GPU(s) {no_ecc:?}")
            });
        } else {
            parts.push("nvidia-smi not checked".into());
        }
        parts.push(if t.xid_check { "no Xids".into() } else { "Xids not checked".into() });
        parts.extend(sampled_line);
        parts.join(", ")
    } else {
        failed.into_iter().chain(unknown).chain(sampled_line).collect::<Vec<_>>().join("; ")
    };
    let mut r = row("cliff", "gpu-health", "N16", status, detail, fix);
    let mut metrics = json!({"gpus": gpus_json, "xid": xids});
    if t.nvidia_smi {
        metrics["vram_sampled"] = json!({"samples": sampled.samples, "min_free_mib": sampled.min_free_mib,
                                         "errors": sampled.errors, "last_error": sampled.last_error});
    }
    r.metrics = Some(metrics);
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    fn host_memory_row_full(
        avail: u64,
        before_used: u64,
        after_used: u64,
        pswpin: Option<(u64, u64)>,
        swap_warn_mib: Option<u64>,
    ) -> crate::schema::Finding {
        use crate::check::Ctx;
        use crate::http::{Client, Deadline};
        use crate::schema::TargetProfile;
        let mem = |used: u64, pin: Option<u64>| HostMemory {
            available_mib: avail,
            swap_total_mib: 8192,
            swap_free_mib: 8192 - used,
            pswpin: pin,
        };
        let snap = |used, pin| Snapshot {
            epoch_s: 0,
            metrics: Err("not read".into()),
            gpus: None,
            host: Some(Ok(mem(used, pin))),
        };
        let mut profile = TargetProfile::default();
        profile.telemetry.swap_warn_mib = swap_warn_mib;
        let client = Client::new("http://127.0.0.1:9/v1", "m", None, 30.0, Deadline::after(5.0)).unwrap();
        let ctx = Ctx::new(client, profile, false, None);
        host_row(&ctx, &snap(before_used, pswpin.map(|p| p.0)), &snap(after_used, pswpin.map(|p| p.1)))
    }

    fn host_memory_row(before_used: u64, after_used: u64, swap_warn_mib: Option<u64>) -> crate::schema::Finding {
        host_memory_row_full(8192, before_used, after_used, None, swap_warn_mib)
    }

    #[test]
    fn swap_at_or_under_the_allowance_passes_and_names_the_mib() {
        let pass = host_memory_row(0, 1, None);
        assert_eq!(pass.status, Status::Pass, "{}", pass.detail);
        assert!(pass.detail.contains("swap grew 1 MiB") && pass.detail.contains("within 64 MiB"), "{}", pass.detail);
        assert_eq!(pass.metrics.as_ref().unwrap()["swap_warn_mib"], 64);
        let edge = host_memory_row(0, 64, None);
        assert_eq!(edge.status, Status::Pass, "{}", edge.detail);
        let warn = host_memory_row(0, 128, None);
        assert_eq!(warn.status, Status::Warn, "{}", warn.detail);
        assert!(warn.detail.contains("swapped 128 MiB"), "{}", warn.detail);
        let strict = host_memory_row(0, 1, Some(0));
        assert_eq!(strict.status, Status::Warn, "{}", strict.detail);
        assert!(strict.detail.contains("swapped 1 MiB"), "{}", strict.detail);
        assert_eq!(strict.metrics.as_ref().unwrap()["swap_warn_mib"], 0);
    }

    #[test]
    fn idle_cold_swapout_with_zero_swapins_and_headroom_passes_while_thrashing_warns() {
        // Post-reboot lazy reclaim: 138 MiB paged out with 25.6 GiB RAM free and 0 swap-ins -> PASS.
        let idle = host_memory_row_full(26214, 0, 138, Some((50, 50)), None);
        assert_eq!(idle.status, Status::Pass, "{}", idle.detail);
        assert!(idle.detail.contains("idle cold-page reclaim") && idle.detail.contains("138 MiB"), "{}", idle.detail);
        assert_eq!(idle.metrics.as_ref().unwrap()["pswpin_delta"], 0);

        // Any swap-in alongside swap growth above 64 MiB -> WARN.
        let active = host_memory_row_full(26214, 0, 138, Some((50, 62)), None);
        assert_eq!(active.status, Status::Warn, "{}", active.detail);
        assert!(active.detail.contains("pswpin +12 pages"), "{}", active.detail);

        // Heavy swap-in thrashing (>= 1024 pages = 4 MiB) even with 0 swap_used growth -> WARN.
        let thrash = host_memory_row_full(26214, 200, 200, Some((100, 1500)), None);
        assert_eq!(thrash.status, Status::Warn, "{}", thrash.detail);
        assert!(thrash.detail.contains("1400 pages swapped back in"), "{}", thrash.detail);

        // Tight RAM headroom (< 4096 MiB) still warns on 138 MiB swap-out even with 0 swap-ins.
        let tight = host_memory_row_full(2048, 0, 138, Some((0, 0)), None);
        assert_eq!(tight.status, Status::Warn, "{}", tight.detail);

        // Above the 512 MiB idle cap still warns even with 0 swap-ins and ample free RAM.
        let huge = host_memory_row_full(26214, 0, 600, Some((0, 0)), None);
        assert_eq!(huge.status, Status::Warn, "{}", huge.detail);

        // Explicit profile swap_warn_mib always overrides the default idle-reclaim allowance.
        let explicit = host_memory_row_full(26214, 0, 138, Some((0, 0)), Some(64));
        assert_eq!(explicit.status, Status::Warn, "{}", explicit.detail);
    }

    #[test]
    fn meminfo_gives_available_ram_and_swap() {
        let m = parse_meminfo(
            "MemTotal: 64000000 kB\nMemAvailable:  2097152 kB\nSwapTotal: 1048576 kB\nSwapFree: 524288 kB\n\
             nr_free_pages 100\npswpin 42\npswpout 99\n",
        )
        .unwrap();
        assert_eq!((m.available_mib, m.swap_used_mib(), m.pswpin), (2048, 512, Some(42)));
        assert!(parse_meminfo("MemTotal: 1 kB\n").unwrap_err().contains("MemAvailable"));
    }

    #[test]
    fn prometheus_sums_label_sets() {
        let text = "# TYPE vllm:num_preemptions_total counter\nvllm:num_preemptions_total{engine=\"0\"} 2\n\
                    vllm:num_preemptions_total{engine=\"1\"} 3\n# TYPE vllm:kv_cache_usage_perc gauge\n\
                    vllm:kv_cache_usage_perc 0.5\n";
        let s = parse_metrics(text, "m").unwrap();
        assert_eq!(first_of(&s, PREEMPTIONS), Some(5.0));
        assert_eq!(first_of(&s, KV_USAGE), Some(0.5));
    }

    #[test]
    fn prometheus_supports_sglang_and_llamacpp_aliases() {
        let sg = "sglang:num_retracted_reqs 4\nsglang:token_usage 0.62\nsglang:generation_tokens_total 1200\n\
                  sglang:cached_tokens_total 800\nsglang:prompt_tokens_total 1000\n\
                  sglang:time_per_output_token_seconds_sum 12.0\nsglang:time_per_output_token_seconds_count 600\n";
        let s = parse_metrics(sg, "m").unwrap();
        assert_eq!(
            (preemption_count(&s), kv_usage(&s), first_of(&s, GENERATED)),
            (Some(4.0), Some(0.62), Some(1200.0))
        );
        assert_eq!((first_of(&s, PREFIX_HITS), first_of(&s, PREFIX_QUERIES)), (Some(800.0), Some(1000.0)));

        let lc = "llamacpp:kv_cache_usage_ratio 0.45\nllamacpp:prompt_tokens_total 500\n\
                  llamacpp:tokens_predicted_total 250\n";
        let l = parse_metrics(lc, "m").unwrap();
        assert_eq!(
            (kv_usage(&l), first_of(&l, REQUESTS), first_of(&l, GENERATED)),
            (Some(0.45), Some(500.0), Some(250.0))
        );
    }

    #[test]
    fn kv_usage_is_the_fullest_engine_never_a_sum() {
        // Two data-parallel engines: counters add up, the usage fraction does not.
        let text = "vllm:num_preemptions_total{engine=\"0\"} 2\nvllm:num_preemptions_total{engine=\"1\"} 3\n\
                    vllm:kv_cache_usage_perc{engine=\"0\"} 0.9\nvllm:kv_cache_usage_perc{engine=\"1\"} 0.8\n";
        let s = parse_metrics(text, "m").unwrap();
        assert_eq!((preemption_count(&s), kv_usage(&s)), (Some(5.0), Some(0.9)));
        // A gauge that is not a fraction is no usage reading.
        assert_eq!(kv_usage(&parse_metrics("vllm:kv_cache_usage_perc 85\n", "m").unwrap()), None);
    }

    #[test]
    fn only_this_models_samples_count() {
        let text =
            "vllm:num_preemptions_total{model_name=\"m\"} 2\nvllm:num_preemptions_total{model_name=\"other\"} 7\n";
        assert_eq!(first_of(&parse_metrics(text, "m").unwrap(), PREEMPTIONS), Some(2.0));
        // A gateway answering with another backend's metrics: not this server's health.
        let err = parse_metrics(text, "absent").unwrap_err();
        assert!(err.contains("other models (m, other)"), "{err}");
    }

    #[test]
    fn nvidia_smi_rows() {
        let g = parse_nvidia_smi(
            "0, NVIDIA RTX A, 32607, 1500, 0, 600.00, 0x0\n1, NVIDIA RTX A, 32607, 900, [N/A], 600.00, 0x0\n",
        )
        .unwrap();
        assert_eq!(g.len(), 2);
        assert_eq!((g[0].free_mib, g[0].ecc_uncorrected), (1500, Some(0)));
        assert_eq!(g[1].ecc_uncorrected, None);
    }

    #[test]
    fn nvidia_smi_non_values_are_unknown() {
        for v in ["[N/A]", " [Not Supported] ", "[Unknown Error]", "N/A", "", "  "] {
            assert_eq!(smi_value(v), None, "{v:?}");
        }
        assert_eq!(smi_value(" 610.57.04 "), Some("610.57.04"));
        let g = parse_nvidia_smi("0, Example GPU, 32607, 900, [Not Supported], 600.00, 0x0\n").unwrap();
        assert_eq!(g[0].ecc_uncorrected, None);
    }

    #[test]
    fn xids() {
        let log = "kernel: NVRM: Xid (PCI:0000:01:00): 79, pid=1, GPU has fallen off the bus.\nkernel: other\n";
        assert_eq!(xid_lines(log).len(), 1);
    }

    #[test]
    fn block_telemetry_computes_step_ms_spec_kv_and_preemptions() {
        let before_txt = "\
# TYPE vllm:engine_step_duration_seconds histogram
vllm:engine_step_duration_seconds_bucket{model_name=\"m\",le=\"0.01\"} 5
vllm:engine_step_duration_seconds_bucket{model_name=\"m\",le=\"+Inf\"} 10
vllm:engine_step_duration_seconds_sum{model_name=\"m\"} 0.100
vllm:engine_step_duration_seconds_count{model_name=\"m\"} 10
# TYPE vllm:spec_decode_num_accepted_tokens_total counter
vllm:spec_decode_num_accepted_tokens_total{model_name=\"m\"} 20
# TYPE vllm:spec_decode_num_drafts_total counter
vllm:spec_decode_num_drafts_total{model_name=\"m\"} 10
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{model_name=\"m\"} 0.25
# TYPE vllm:num_preemptions_total counter
vllm:num_preemptions_total{model_name=\"m\"} 1
process_start_time_seconds 1000
";
        let after_txt = "\
# TYPE vllm:engine_step_duration_seconds histogram
vllm:engine_step_duration_seconds_bucket{model_name=\"m\",le=\"0.01\"} 15
vllm:engine_step_duration_seconds_bucket{model_name=\"m\",le=\"+Inf\"} 30
vllm:engine_step_duration_seconds_sum{model_name=\"m\"} 0.350
vllm:engine_step_duration_seconds_count{model_name=\"m\"} 30
# TYPE vllm:spec_decode_num_accepted_tokens_total counter
vllm:spec_decode_num_accepted_tokens_total{model_name=\"m\"} 70
# TYPE vllm:spec_decode_num_drafts_total counter
vllm:spec_decode_num_drafts_total{model_name=\"m\"} 30
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{model_name=\"m\"} 0.42
# TYPE vllm:num_preemptions_total counter
vllm:num_preemptions_total{model_name=\"m\"} 3
process_start_time_seconds 1000
";
        let b = parse_metrics(before_txt, "m").unwrap();
        let a = parse_metrics(after_txt, "m").unwrap();
        let t = block_telemetry(Some("http://127.0.0.1:8000/metrics".into()), &b, &a);
        // (0.350 - 0.100) / (30 - 10) * 1000 = 12.5 ms
        assert!((t.step_ms.unwrap() - 12.5).abs() < 1e-6, "{t:?}");
        assert_eq!(t.step_metric.as_deref(), Some("vllm:engine_step_duration_seconds"));
        assert_eq!(t.step_count, Some(20.0));
        // (70 - 20) / (30 - 10) = 2.5
        assert!((t.accepted_per_step.unwrap() - 2.5).abs() < 1e-6, "{t:?}");
        assert_eq!(t.kv_cache_usage, Some(0.42));
        assert_eq!(t.preemptions, Some(2.0));
    }

    #[test]
    fn block_telemetry_falls_back_to_itl_and_drops_deltas_on_restart() {
        let before = parse_metrics(
            "vllm:inter_token_latency_seconds_sum 1.0\nvllm:inter_token_latency_seconds_count 100\n\
             process_start_time_seconds 100\nvllm:kv_cache_usage_perc 0.3\n",
            "m",
        )
        .unwrap();
        let after = parse_metrics(
            "vllm:inter_token_latency_seconds_sum 1.5\nvllm:inter_token_latency_seconds_count 150\n\
             process_start_time_seconds 100\nvllm:kv_cache_usage_perc 0.2\n",
            "m",
        )
        .unwrap();
        let t = block_telemetry(None, &before, &after);
        assert!((t.step_ms.unwrap() - 10.0).abs() < 1e-6, "{t:?}");
        assert_eq!(t.step_metric.as_deref(), Some("vllm:inter_token_latency_seconds"));
        assert_eq!(t.kv_cache_usage, Some(0.3));

        let restarted = parse_metrics(
            "vllm:inter_token_latency_seconds_sum 0.2\nvllm:inter_token_latency_seconds_count 20\n\
             process_start_time_seconds 200\nvllm:kv_cache_usage_perc 0.1\n",
            "m",
        )
        .unwrap();
        let t2 = block_telemetry(None, &before, &restarted);
        assert_eq!(t2.step_ms, None);
        assert_eq!(t2.preemptions, None);
        assert_eq!(t2.kv_cache_usage, Some(0.3));
    }

    #[test]
    fn apple_silicon_telemetry_parsers_handle_macos_outputs() {
        let vm = "\
Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                  3000000.
Pages active:                                1500000.
Pages inactive:                              1500000.
Pages speculative:                             10000.
Pages wired down:                             400000.
Pages purgeable:                               10000.
";
        // 128 GiB = 131072 MiB; avail pages = 4,520,000 * 16384 / 1048576 = 70625 MiB
        let (total_mib, free_mib) = parse_vm_stat(vm, 128u64 * 1024 * 1024 * 1024).unwrap();
        assert_eq!(total_mib, 131_072);
        assert_eq!(free_mib, 70_625);
        assert!(parse_vm_stat("unrelated output", 1024 * 1024).is_err());

        let pressure = "The system has 137438953472 (8388608 pages with a page size of 16384).\n\
                        System-wide memory free percentage: 82%\n";
        assert_eq!(parse_memory_pressure_pct(pressure), Some(82));
        assert_eq!(parse_memory_pressure_pct("no match"), None);

        let ioreg = r#"  |   "gpu-core-count" = 40"#;
        assert_eq!(parse_ioreg_gpu_cores(ioreg), Some(40));
        assert_eq!(parse_ioreg_gpu_cores("no cores"), None);

        let swap = "vm.swapusage: total = 2048.00M  used = 935.38M  free = 1112.62M  (encrypted)\n";
        assert_eq!(parse_macos_swapusage(swap), Some((2048, 1113)));
    }

    #[test]
    fn rocm_vram_csv_and_unified_nvidia_na_are_handled() {
        let rocm = "device,Card series,VRAM Total Memory (B),VRAM Total Used Memory (B)\n\
                    card0,Instinct MI300X,206158430208,53687091200\n";
        let g = parse_rocm_smi_vram_csv(rocm).unwrap();
        assert_eq!(g.len(), 1);
        assert_eq!(g[0].index, 0);
        assert_eq!(g[0].name, "Instinct MI300X");
        assert_eq!(g[0].total_mib, 196_608);
        assert_eq!(g[0].free_mib, 145_408);

        // Unified-memory NVIDIA GPU reporting [N/A] VRAM produces total_mib=0 and does not record fake 0 MiB free.
        let unified = parse_nvidia_smi("0, NVIDIA GB10, [N/A], [N/A], [N/A], [N/A], 0x0\n").unwrap();
        assert_eq!((unified[0].total_mib, unified[0].free_mib), (0, 0));
        let mut s = Sampled::default();
        s.record_reading(Ok((unified, false, None, None)));
        assert_eq!(s.samples, 1);
        assert!(s.min_free_mib.is_empty());
    }
}
