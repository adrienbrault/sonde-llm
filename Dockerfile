# syntax=docker/dockerfile:1
# Static musl binary on distroless: no shell, no package manager, CA roots for HTTPS targets, runs as nonroot.
FROM rust:1-alpine AS build
RUN apk add --no-cache musl-dev
WORKDIR /src

# Optional profile overrides (e.g. CI smoke builds pass OPT_LEVEL=0, LTO=off, CODEGEN_UNITS=16 for fast multi-core
# builds; unset by default so production/release builds keep Cargo.toml's full thin-LTO size-optimized profile).
ARG CARGO_PROFILE_RELEASE_OPT_LEVEL
ARG CARGO_PROFILE_RELEASE_LTO
ARG CARGO_PROFILE_RELEASE_CODEGEN_UNITS

# Copy only the binary's build inputs (never tests/, docs/, skills/, .github/) so unrelated edits hit layer cache.
# BuildKit cache mounts persist compiled crates across Cargo.toml version bumps and src/ edits.
# The image has no .git: pass the build (`--build-arg SONDE_LLM_BUILD=$(git describe --always --dirty --abbrev=7
# --exclude='*')`, the label build.rs gives a checkout) so receipts and --version name it; without it they say `unknown`.
ARG SONDE_LLM_BUILD
COPY Cargo.toml Cargo.lock build.rs ./
COPY src ./src
COPY assets ./assets
COPY needs.json ./
RUN --mount=type=cache,id=sonde-cargo-registry,target=/usr/local/cargo/registry \
    --mount=type=cache,id=sonde-cargo-git,target=/usr/local/cargo/git \
    --mount=type=cache,id=sonde-cargo-target,target=/src/target \
    cargo build --release --locked && cp target/release/sonde-llm /sonde-llm

FROM gcr.io/distroless/static-debian12:nonroot
COPY --from=build /sonde-llm /usr/local/bin/sonde-llm
ENTRYPOINT ["/usr/local/bin/sonde-llm"]
CMD ["--help"]
