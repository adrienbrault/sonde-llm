<!-- SPDX-License-Identifier: MIT -->

# Patches

One ordered, numbered series: `NN-purpose.sh`, applied in order by the Dockerfile's release stage. Each script names the upstream file it targets and the base it applies to, fails when its anchor text is missing, and checks the patched text afterwards. Credit each in `THIRD_PARTY.md`. A file written for this repository carries an MIT `SPDX-License-Identifier` header in its first 10 lines, or, when it cannot carry a comment (JSON, binary data), a `SOURCE-INVENTORY.json` entry with its SPDX expression and neither upstream nor commit. A file taken from elsewhere keeps its upstream header or is listed by path, with its upstream commit and SPDX expression, in `THIRD_PARTY.md` or `SOURCE-INVENTORY.json`.
