# syntax=docker/dockerfile:1
# Static musl binary on distroless: no shell, no package manager, CA roots for HTTPS targets, runs as nonroot.
FROM rust:1-alpine AS build
RUN apk add --no-cache musl-dev
WORKDIR /src

# Optional profile overrides (e.g. CI smoke builds pass LTO=off, CODEGEN_UNITS=16 for 5x faster multi-core builds;
# unset by default so production/release builds keep Cargo.toml's full thin-LTO size-optimized profile).
ARG CARGO_PROFILE_RELEASE_LTO
ARG CARGO_PROFILE_RELEASE_CODEGEN_UNITS

# Pre-build dependencies in their own layer so remote BuildKit caches (type=gha) reuse them while Cargo.lock is steady.
# `cargo clean -p sonde-llm --release` removes every stub artifact and fingerprint while keeping all compiled deps.
COPY Cargo.toml Cargo.lock build.rs ./
RUN mkdir -p src/bin \
    && printf 'pub fn _stub() {}\n' > src/lib.rs \
    && printf 'fn main() {}\n' > src/main.rs \
    && printf 'fn main() {}\n' > src/bin/sonde-fake-adapter.rs \
    && cargo build --release --locked \
    && cargo clean -p sonde-llm --release \
    && rm -rf src

# Copy only the binary's build inputs (never tests/, docs/, skills/, .github/) so unrelated edits reuse the cached binary.
# The image has no .git: pass the build (`--build-arg SONDE_LLM_BUILD=$(git describe --always --dirty --abbrev=7
# --exclude='*')`, the label build.rs gives a checkout) so receipts and --version name it; without it they say `unknown`.
ARG SONDE_LLM_BUILD
COPY src ./src
COPY assets ./assets
COPY needs.json ./
RUN cargo build --release --locked && cp target/release/sonde-llm /sonde-llm

FROM gcr.io/distroless/static-debian12:nonroot
COPY --from=build /sonde-llm /usr/local/bin/sonde-llm
ENTRYPOINT ["/usr/local/bin/sonde-llm"]
CMD ["--help"]
