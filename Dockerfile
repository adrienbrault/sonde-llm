# syntax=docker/dockerfile:1
# Static musl binary on distroless: no shell, no package manager, CA roots for HTTPS targets, runs as nonroot.
FROM rust:1-alpine AS build
RUN apk add --no-cache musl-dev
WORKDIR /src

# Pre-build dependencies in their own layer so remote BuildKit caches (type=gha) reuse them while Cargo.lock is steady.
COPY Cargo.toml Cargo.lock build.rs ./
RUN mkdir -p src/bin \
    && printf 'pub fn _stub() {}\n' > src/lib.rs \
    && printf 'fn main() {}\n' > src/main.rs \
    && printf 'fn main() {}\n' > src/bin/sonde-fake-adapter.rs \
    && cargo build --release --locked \
    && rm -rf src \
       target/release/sonde-llm* \
       target/release/libsonde_llm* \
       target/release/deps/sonde_llm* \
       target/release/deps/libsonde_llm* \
       target/release/.fingerprint/sonde-llm-* \
       target/release/build/sonde-llm-*

# The image has no .git: pass the build (`--build-arg SONDE_LLM_BUILD=$(git describe --always --dirty --abbrev=7
# --exclude='*')`, the label build.rs gives a checkout) so receipts and --version name it; without it they say `unknown`.
ARG SONDE_LLM_BUILD
COPY . .
RUN cargo build --release --locked && cp target/release/sonde-llm /sonde-llm

FROM gcr.io/distroless/static-debian12:nonroot
COPY --from=build /sonde-llm /usr/local/bin/sonde-llm
ENTRYPOINT ["/usr/local/bin/sonde-llm"]
CMD ["--help"]
