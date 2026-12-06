# SPDX-License-Identifier: MIT
# {{name}}: the serving image, one stage per release. `docker build .` builds the last stage, the served release;
# keep the previous served stage as the rollback target.
#   base  the engine image, pinned by digest
#   r1    the first release: the patch series applied and checked, the engine proven
# Nothing host-specific goes inside: weights, caches, device pins, ports and credentials are run-time mounts and flags.

# Pulled from {{engine_image}}:<tag> on <date>. PLACEHOLDER: replace the zeros with the tag's digest.
FROM {{engine_image}}@sha256:0000000000000000000000000000000000000000000000000000000000000000 AS base

FROM base AS r1
ARG RECIPE_SOURCE=unset
ARG RECIPE_REVISION=unset
# Patches go last, so changing one rebuilds from the cache in seconds. Each script fails the build when its anchor
# is missing and checks the patched text afterwards.
COPY patches/ /opt/recipe/patches/
RUN set -eu; for p in /opt/recipe/patches/[0-9]*.sh; do [ -e "$p" ] || continue; echo "applying $p"; sh "$p"; done
# Prove the engine imports and print the versions it was built against: an ABI mismatch fails here, not at boot.
RUN {{engine_check}}
LABEL org.opencontainers.image.source="$RECIPE_SOURCE" \
      org.opencontainers.image.revision="$RECIPE_REVISION" \
      org.opencontainers.image.base.digest="sha256:0000000000000000000000000000000000000000000000000000000000000000"
