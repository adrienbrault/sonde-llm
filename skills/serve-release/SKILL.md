---
name: serve-release
description: Ship a serving recipe image with sonde-llm's zero-drift release (bake, qualify that exact digest, promote with rollback, publish dated and latest tags). Use when baking patches into a recipe image, promoting a qualified image to the serving unit, or pushing a recipe image to a registry.
---

# Release one digest

The image that was qualified is the image that serves and the image that is published: every step after the build names it by digest. Run in order; stop at the first step whose criterion fails.

1. **Bake.** `sonde-llm release bake --context <recipe repo> --tag <name:dev> [--stage SRC=DEST ...] --record-out bake.json`. Done when `bake.json` holds an `image_id` (`sha256:...`). Lay out the Dockerfile and iterate with bind-mounted overlays as in [RECIPES.md](../../RECIPES.md) before this step; bake only finished files.
2. **Qualify that ID.** Boot exactly `image_id` on a staging port or slot and follow the serve-qualify skill through bench, passing `--image-digest <image_id>`. Done when `gate.json` is PASS under `--strict` and bench printed no `not publishable:` line.
3. **Promote.** `sonde-llm release promote --pin-file <file the unit reads> --image <repo@sha256:... or image_id> --receipt receipt.json --container <serving container> --base-url <url>/v1 --profile <profile> -- <restart argv>`. It refuses an image without a publishable receipt that measured it, and keeps the new image only when the check after the restart is PASS (WARN rolls back); `--container` proves the restarted listener runs the promoted image. Done when the record's `outcome` is `promoted`. `rolled-back` means the previous pin is serving again: investigate before retrying. `rollback-failed` needs a human now.
4. **Publish.** `sonde-llm release publish --image-id <image_id> --repo <registry/repo> --receipt receipt.json [--docker-host ssh://<credential host>] --record-out publish.json`. Done when the record has a `repo_digest`; put the dated tag in quick-start commands and the `@sha256:` digest in the provenance block, then render the README from the receipt.

Runtime specifics (model paths, adapters, device pins) stay runtime flags and mounts, so the same digest serves everywhere it is qualified.
