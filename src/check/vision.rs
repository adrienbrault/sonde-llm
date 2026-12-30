//! N01–N02: the agent can read screenshots, a resent conversation keeps more than `min_images` of them, and
//! multi-screenshot cold/warm ingestion latency is measured.

use base64::Engine;
use serde_json::{Value, json};

use super::{Ctx, Probe, run_probe};
use crate::http::{ApiResult, opts};
use crate::schema::{Findings, Status};

/// Default multi-screenshot ingestion perf shape: 16 x 1280x800 (~1,000 tokens/image on Qwen4/VLM processors).
pub const INGEST_IMAGES: u32 = 16;
pub const INGEST_WIDTH: u32 = 1280;
pub const INGEST_HEIGHT: u32 = 800;

/// Cold + warm multi-screenshot ingestion measurement shared by `gate` (`image-ingest`) and `bench` (`receipt.vision`).
#[derive(Debug, Clone)]
pub struct IngestResult {
    pub images: u32,
    pub width: u32,
    pub height: u32,
    pub prompt_tokens: Option<u64>,
    pub cached_tokens: Option<u64>,
    pub cold_ttft_s: f64,
    pub cold_wall_s: f64,
    pub warm_ttft_s: f64,
    pub warm_wall_s: f64,
    pub cold_ms_per_image: f64,
    pub warm_ms_per_image: f64,
    pub ok: bool,
}

impl IngestResult {
    pub fn summary(&self) -> String {
        let cached = self.cached_tokens.map(|c| format!(", {c} cached")).unwrap_or_default();
        format!(
            "{} x {}x{} screenshots: cold {:.2} s TTFT ({:.0} ms/img), warm {:.2} s TTFT ({:.0} ms/img{cached})",
            self.images,
            self.width,
            self.height,
            self.cold_ttft_s,
            self.cold_ms_per_image,
            self.warm_ttft_s,
            self.warm_ms_per_image,
        )
    }

    pub fn metrics(&self) -> Value {
        json!({
            "images": self.images,
            "width": self.width,
            "height": self.height,
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "cold_ttft_s": (self.cold_ttft_s * 1000.0).round() / 1000.0,
            "cold_wall_s": (self.cold_wall_s * 1000.0).round() / 1000.0,
            "warm_ttft_s": (self.warm_ttft_s * 1000.0).round() / 1000.0,
            "warm_wall_s": (self.warm_wall_s * 1000.0).round() / 1000.0,
            "cold_ms_per_image": (self.cold_ms_per_image * 10.0).round() / 10.0,
            "warm_ms_per_image": (self.warm_ms_per_image * 10.0).round() / 10.0,
        })
    }
}

/// Extract a validated [`crate::bench::receipt::VisionBench`] from a passing `live/image-ingest` gate finding on the
/// same boot so `qualify` avoids running the identical multi-screenshot cold+warm ingestion benchmark twice.
pub fn bench_from_finding(
    findings: &[crate::schema::Finding],
    expected_images: u32,
) -> Option<crate::bench::receipt::VisionBench> {
    let f = findings.iter().find(|f| f.layer == "live" && f.id == "image-ingest" && f.status == Status::Pass)?;
    let v: crate::bench::receipt::VisionBench = serde_json::from_value(f.metrics.as_ref()?.clone()).ok()?;
    let dims_ok = v.images == expected_images && v.width == INGEST_WIDTH && v.height == INGEST_HEIGHT;
    let nums_ok =
        [v.cold_ttft_s, v.cold_wall_s, v.warm_ttft_s, v.warm_wall_s, v.cold_ms_per_image, v.warm_ms_per_image]
            .into_iter()
            .all(|x| x.is_finite() && x >= 0.0);
    (dims_ok && nums_ok).then_some(v)
}

/// A solid-colour PNG as a data URL (generated, never read from disk). When `salt` is `Some(s)`, pixel `(0, 0)` is
/// perturbed from `s` so each generated image has a distinct byte/pixel hash and defeats encoder/prefix dedup while
/// remaining visually identical to `rgb`.
pub fn salted_png_url(width: u32, height: u32, rgb: [u8; 3], salt: Option<u32>) -> String {
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, width, height);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        enc.set_compression(png::Compression::Fast);
        let mut w = enc.write_header().expect("in-memory PNG header");
        let n = (width as usize) * (height as usize);
        let mut pixels = Vec::with_capacity(n * 3);
        for _ in 0..n {
            pixels.extend_from_slice(&rgb);
        }
        if let Some(s) = salt
            && pixels.len() >= 3
        {
            pixels[0] = rgb[0].wrapping_sub((s & 0x1f) as u8);
            pixels[1] = rgb[1].wrapping_add(((s >> 5) & 0x3f) as u8);
            pixels[2] = rgb[2].wrapping_add(((s >> 11) & 0x3f) as u8);
        }
        w.write_image_data(&pixels).expect("in-memory PNG data");
    }
    format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(out))
}

/// A 64x64 solid-colour PNG as a data URL (generated, never read from disk).
pub fn png_url(rgb: [u8; 3]) -> String {
    salted_png_url(64, 64, rgb, None)
}

/// A private image file inline as a data URL, its type sniffed from its first bytes (PNG, JPEG, GIF, WebP): None for
/// anything else, which is never sent.
pub fn data_url(bytes: &[u8]) -> Option<String> {
    let mime = match bytes {
        [0x89, b'P', b'N', b'G', ..] => "image/png",
        [0xff, 0xd8, 0xff, ..] => "image/jpeg",
        [b'G', b'I', b'F', b'8', ..] => "image/gif",
        [b'R', b'I', b'F', b'F', _, _, _, _, b'W', b'E', b'B', b'P', ..] => "image/webp",
        _ => return None,
    };
    Some(format!("data:{mime};base64,{}", base64::engine::general_purpose::STANDARD.encode(bytes)))
}

pub fn image_part() -> Value {
    json!({"type": "image_url", "image_url": {"url": png_url([255, 0, 0])}})
}

fn salted_image_part(width: u32, height: u32, salt: u32) -> Value {
    json!({"type": "image_url", "image_url": {"url": salted_png_url(width, height, [255, 0, 0], Some(salt))}})
}

fn is_red(text: &str) -> bool {
    let t = text.trim().trim_end_matches(['.', '!']).trim();
    t.eq_ignore_ascii_case("red")
}

pub async fn run(ctx: &Ctx, f: &mut Findings) {
    if run_read_and_history(ctx, f).await {
        run_ingest(ctx, f).await;
    }
}

/// Runs N01 `image-read` and, when vision is served/expected, N02 `image-history`.
/// Returns `true` when N02 `image-ingest` should follow (run isolated in `run_live`).
pub(crate) async fn run_read_and_history(ctx: &Ctx, f: &mut Findings) -> bool {
    if run_read(ctx, f).await {
        run_history(ctx, f).await;
        true
    } else {
        false
    }
}

/// N01 alone (`gate --smoke` runs only this one); true when N02 should follow.
pub async fn run_read(ctx: &Ctx, f: &mut Findings) -> bool {
    let p = &ctx.profile;
    let wanted = p.vision;
    if wanted == Some(false) {
        f.add(
            "image-read",
            "N01",
            Status::Skip,
            format!("n/a (text-only recipe): {}", p.text_only_reason.clone().unwrap_or_default()),
        );
        return false;
    }
    if wanted.is_none() && !ctx.auto {
        f.add("image-read", "N01", Status::Skip, "vision not declared by the profile (set vision: true or false)");
        return false;
    }
    let c = ctx.clone();
    let fut = Box::pin(async move {
        let messages = json!([{"role": "user", "content": [image_part(), {"type": "text", "text": "What color is this image? One word."}]}]);
        let max_tokens = c.profile.max_tokens().min(512);
        match c.client.chat(messages, opts(&[("max_tokens", json!(max_tokens))])).await {
            Err(e) if c.auto && matches!(e.status(), Some(400 | 422 | 404 | 501)) => {
                Ok(Probe::new(Status::Skip, format!("vision not served ({e})"), Value::Null))
            }
            Err(e) => Err(e),
            Ok(r) => {
                c.note_reasoning(&r);
                Ok(Probe::ok(
                    r.terminal_ok() && is_red(&r.message.content),
                    "Generated red PNG must be read correctly",
                    r.metrics(),
                ))
            }
        }
    });
    run_probe(f, &ctx.client, "image-read", "N01", "Enable and qualify vision; expose images in the client.", fut)
        .await;
    let served = f.items.last().is_some_and(|x| x.status == Status::Pass);
    if served {
        ctx.vision_seen.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    served || !ctx.auto
}

pub(crate) async fn run_history(ctx: &Ctx, f: &mut Findings) {
    let c = ctx.clone();
    let count = ctx.profile.min_images as usize + 1;
    let fut = Box::pin(async move {
        let mut messages = Vec::new();
        for k in 0..count {
            messages.push(json!({"role": "user", "content": [salted_image_part(64, 64, k as u32 + 1), {"type": "text", "text": format!("Screenshot {} of the app.", k + 1)}]}));
            messages.push(json!({"role": "assistant", "content": "Noted."}));
        }
        messages.push(json!({"role": "user", "content": "What color were all the screenshots? One word."}));
        let max_tokens = c.profile.max_tokens().min(512);
        let r = c
            .client
            .chat(Value::Array(messages), opts(&[("max_tokens", json!(max_tokens)), ("stream", json!(true))]))
            .await?;
        let ttft = r.ttft_s.unwrap_or(r.wall_s);
        let mut metrics = r.metrics();
        if let Some(o) = metrics.as_object_mut() {
            o.insert("images".into(), json!(count));
        }
        Ok(Probe::ok(
            r.terminal_ok() && is_red(&r.message.content),
            format!(
                "Whole conversation with {count} distinct screenshots (min_images {} + 1) accepted and read (TTFT {:.2} s)",
                count - 1,
                ttft
            ),
            metrics,
        ))
    });
    run_probe(
        f,
        &ctx.client,
        "image-history",
        "N02",
        "Raise the per-prompt image cap above min_images (e.g. --limit-mm-per-prompt) and qualify again.",
        fut,
    )
    .await;
}

/// Measure cold and warm (identical repeat) multi-screenshot ingestion TTFT.
pub async fn measure_ingest(
    ctx: &Ctx,
    images: u32,
    width: u32,
    height: u32,
    salt_base: u32,
) -> ApiResult<IngestResult> {
    let mut messages = Vec::with_capacity(images as usize * 2 + 1);
    for k in 0..images {
        messages.push(json!({
            "role": "user",
            "content": [
                salted_image_part(width, height, salt_base + k),
                {"type": "text", "text": format!("Screenshot {} of the app.", k + 1)}
            ]
        }));
        messages.push(json!({"role": "assistant", "content": "Noted."}));
    }
    messages.push(json!({"role": "user", "content": "What color were all the screenshots? One word."}));
    let payload = Value::Array(messages);
    let max_tokens = ctx.profile.max_tokens().min(512);
    let extra = opts(&[("max_tokens", json!(max_tokens)), ("stream", json!(true))]);

    let cold = ctx.client.chat(payload.clone(), extra.clone()).await?;
    let warm = ctx.client.chat(payload, extra).await?;

    let cold_ttft_s = cold.ttft_s.unwrap_or(cold.wall_s);
    let warm_ttft_s = warm.ttft_s.unwrap_or(warm.wall_s);
    let denom = f64::from(images.max(1));
    let ok = cold.terminal_ok() && is_red(&cold.message.content) && warm.terminal_ok() && is_red(&warm.message.content);
    Ok(IngestResult {
        images,
        width,
        height,
        prompt_tokens: cold.prompt_tokens(),
        cached_tokens: warm.cached_tokens(),
        cold_ttft_s,
        cold_wall_s: cold.wall_s,
        warm_ttft_s,
        warm_wall_s: warm.wall_s,
        cold_ms_per_image: cold_ttft_s * 1000.0 / denom,
        warm_ms_per_image: warm_ttft_s * 1000.0 / denom,
        ok,
    })
}

pub(crate) async fn run_ingest(ctx: &Ctx, f: &mut Findings) {
    let c = ctx.clone();
    // Respect small custom min_images profiles while defaulting to 16 screenshots when cap allows.
    let images = INGEST_IMAGES.min(ctx.profile.min_images.max(1));
    let salt_base = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(1000, |d| (d.as_nanos() % 1_000_000_000) as u32);
    let fut = Box::pin(async move {
        let res = measure_ingest(&c, images, INGEST_WIDTH, INGEST_HEIGHT, salt_base).await?;
        Ok(Probe::ok(res.ok, res.summary(), res.metrics()))
    });
    run_probe(
        f,
        &ctx.client,
        "image-ingest",
        "N02",
        "Check multimodal preprocessing / frontend CPU overhead (e.g. Rust vs Python frontend) and image cap.",
        fut,
    )
    .await;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn png_and_colour() {
        assert!(png_url([255, 0, 0]).starts_with("data:image/png;base64,iVBORw0KGgo"));
        assert_ne!(salted_png_url(64, 64, [255, 0, 0], Some(1)), salted_png_url(64, 64, [255, 0, 0], Some(2)));
        assert!(is_red(" Red."));
        assert!(!is_red("reddish"));
    }

    #[test]
    fn bench_from_finding_validates_status_dims_and_finite_numbers() {
        let res = IngestResult {
            images: 16,
            width: INGEST_WIDTH,
            height: INGEST_HEIGHT,
            prompt_tokens: Some(4200),
            cached_tokens: Some(4100),
            cold_ttft_s: 3.1234,
            cold_wall_s: 3.2345,
            warm_ttft_s: 0.4567,
            warm_wall_s: 0.5678,
            cold_ms_per_image: 195.21,
            warm_ms_per_image: 28.54,
            ok: true,
        };
        let pass = crate::schema::Finding {
            layer: "live".into(),
            id: "image-ingest".into(),
            need: "N02".into(),
            status: crate::schema::Status::Pass,
            detail: res.summary(),
            location: String::new(),
            fix: String::new(),
            metrics: Some(res.metrics()),
        };
        let reused = bench_from_finding(std::slice::from_ref(&pass), 16).expect("valid PASS finding must reuse");
        assert_eq!((reused.images, reused.width, reused.height), (16, INGEST_WIDTH, INGEST_HEIGHT));
        assert_eq!((reused.prompt_tokens, reused.cached_tokens), (Some(4200), Some(4100)));
        assert_eq!((reused.cold_ttft_s, reused.warm_ttft_s), (3.123, 0.457));
        assert_eq!((reused.cold_ms_per_image, reused.warm_ms_per_image), (195.2, 28.5));

        // Wrong image count, non-PASS status, or negative metric must refuse reuse.
        assert!(bench_from_finding(std::slice::from_ref(&pass), 8).is_none());
        let mut warn = pass.clone();
        warn.status = crate::schema::Status::Warn;
        assert!(bench_from_finding(&[warn], 16).is_none());
        let mut bad_num = pass;
        bad_num.metrics.as_mut().unwrap()["cold_ttft_s"] = json!(-1.0);
        assert!(bench_from_finding(&[bad_num], 16).is_none());
    }
}
