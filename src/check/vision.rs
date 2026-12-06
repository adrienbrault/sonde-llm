//! N01–N02: the agent can read screenshots, and a resent conversation keeps the required number of them.

use base64::Engine;
use serde_json::{Value, json};

use super::{Ctx, Probe, run_probe};
use crate::http::opts;
use crate::schema::{Findings, Status};

/// A 64x64 solid-colour PNG as a data URL (generated, never read from disk).
pub fn png_url(rgb: [u8; 3]) -> String {
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, 64, 64);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        let mut w = enc.write_header().expect("in-memory PNG header");
        let pixels: Vec<u8> = rgb.iter().copied().cycle().take(64 * 64 * 3).collect();
        w.write_image_data(&pixels).expect("in-memory PNG data");
    }
    format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(out))
}

pub fn image_part() -> Value {
    json!({"type": "image_url", "image_url": {"url": png_url([255, 0, 0])}})
}

fn is_red(text: &str) -> bool {
    let t = text.trim().trim_end_matches(['.', '!']).trim();
    t.eq_ignore_ascii_case("red")
}

pub async fn run(ctx: &Ctx, f: &mut Findings) {
    if run_read(ctx, f).await {
        run_history(ctx, f).await;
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

async fn run_history(ctx: &Ctx, f: &mut Findings) {
    let c = ctx.clone();
    let count = ctx.profile.min_images as usize + 1;
    let fut = Box::pin(async move {
        let mut messages = Vec::new();
        for k in 0..count {
            messages.push(json!({"role": "user", "content": [image_part(), {"type": "text", "text": format!("Screenshot {} of the app.", k + 1)}]}));
            messages.push(json!({"role": "assistant", "content": "Noted."}));
        }
        messages.push(json!({"role": "user", "content": "What color were all the screenshots? One word."}));
        let max_tokens = c.profile.max_tokens().min(512);
        let r = c.client.chat(Value::Array(messages), opts(&[("max_tokens", json!(max_tokens))])).await?;
        Ok(Probe::ok(
            r.terminal_ok() && is_red(&r.message.content),
            format!("Whole conversation with {count} screenshots (min_images {} + 1) accepted and read", count - 1),
            r.metrics(),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn png_and_colour() {
        assert!(png_url([255, 0, 0]).starts_with("data:image/png;base64,iVBORw0KGgo"));
        assert!(is_red(" Red."));
        assert!(!is_red("reddish"));
    }
}
