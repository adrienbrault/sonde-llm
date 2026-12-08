# syntax=docker/dockerfile:1
# Static musl binary on distroless: no shell, no package manager, CA roots for HTTPS targets, runs as nonroot.
FROM rust:1-alpine AS build
RUN apk add --no-cache musl-dev
WORKDIR /src
# The image has no .git: pass the build (`--build-arg SONDE_LLM_BUILD=$(git describe --always --dirty --abbrev=7
# --exclude='*')`, the label build.rs gives a checkout) so receipts and --version name it; without it they say `unknown`.
ARG SONDE_LLM_BUILD
COPY . .
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    cargo build --release --locked && cp target/release/sonde-llm /sonde-llm

FROM gcr.io/distroless/static-debian12:nonroot
COPY --from=build /sonde-llm /usr/local/bin/sonde-llm
ENTRYPOINT ["/usr/local/bin/sonde-llm"]
CMD ["--help"]
