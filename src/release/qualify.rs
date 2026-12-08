//! Whether a receipt qualifies a release: `promote` and `publish` act only on what a publishable receipt measured.

use super::manifest::Manifest;
use crate::bench::receipt::Receipt;

/// Why `r` does not qualify releasing `image_ids` (the reference and what it resolves to) with `released`, the
/// manifest being released; empty when it does. A receipt that records a manifest binds every release to it, so a
/// release that names none does not qualify; only a receipt without one is judged on the image digest alone.
/// `waived` gate rows (`layer/id`, already resolved against this receipt) leave the reasons; nothing else does.
pub fn reasons(r: &Receipt, image_ids: &[&str], released: Option<&Manifest>, waived: &[String]) -> Vec<String> {
    let mut why = r.unpublishable_waiving(waived);
    match r.recipe.image_digest.as_deref() {
        Some(d) if image_ids.contains(&d) => {}
        Some(d) => why.push(format!("the receipt measured {d}, not this image")),
        None => {}
    }
    match (&r.recipe.manifest, released) {
        (None, None) => {}
        (Some(_), None) => why.push(
            "the receipt binds a manifest: pass --manifest (the checkpoint and flags it qualified are its \
             recipe.manifest)"
                .into(),
        ),
        (None, Some(_)) => why.push(
            "the receipt records no release manifest (written before manifests, or bench without \
             --checkpoint-revision/--checkpoint-dir): it cannot show which checkpoint and flags were qualified"
                .into(),
        ),
        (Some(q), Some(released)) => match q.verify() {
            Err(e) => why.push(format!("the receipt's manifest {e}")),
            Ok(()) => why.extend(q.differences(released)),
        },
    }
    why
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::release::manifest::{Checkpoint, FROM_LAUNCHER, Flags};

    fn receipt() -> Receipt {
        serde_json::from_str(include_str!("../../tests/fixtures/sample_receipt.json")).unwrap()
    }

    fn manifest(image: &str, revision: &str) -> Manifest {
        let flags = Flags::new(FROM_LAUNCHER, [("--max-model-len".to_string(), "4096".to_string())]);
        Manifest::new(image, Checkpoint::new(Some(revision.into()), None).unwrap(), flags).unwrap()
    }

    #[test]
    fn a_receipt_for_one_checkpoint_does_not_qualify_another_on_the_same_image() {
        let mut r = receipt();
        let image = r.recipe.image_digest.clone().unwrap();
        r.recipe.manifest = Some(manifest(&image, "checkpoint-x"));
        assert!(reasons(&r, &[&image], Some(&manifest(&image, "checkpoint-x")), &[]).is_empty());
        let why = reasons(&r, &[&image], Some(&manifest(&image, "checkpoint-y")), &[]);
        assert_eq!(why.len(), 1, "{why:?}");
        assert!(why[0].starts_with("checkpoint revision") && why[0].contains("checkpoint-y"), "{why:?}");
        // The receipt binds its manifest: a release that names none does not qualify on the image alone.
        let why = reasons(&r, &[&image], None, &[]);
        assert!(why.len() == 1 && why[0].starts_with("the receipt binds a manifest: pass --manifest"), "{why:?}");
        // A receipt without one is judged on the image, as before manifests.
        assert!(reasons(&receipt(), &[&image], None, &[]).is_empty());
    }

    #[test]
    fn a_legacy_receipt_cannot_qualify_a_manifest_and_an_edited_one_is_named() {
        let mut r = receipt();
        let image = r.recipe.image_digest.clone().unwrap();
        let why = reasons(&r, &[&image], Some(&manifest(&image, "x")), &[]);
        assert!(why.len() == 1 && why[0].contains("records no release manifest"), "{why:?}");
        let mut edited = manifest(&image, "x");
        edited.checkpoint.revision = Some("y".into());
        r.recipe.manifest = Some(edited);
        let why = reasons(&r, &[&image], Some(&manifest(&image, "y")), &[]);
        assert!(why.len() == 1 && why[0].contains("edited"), "{why:?}");
    }
}
