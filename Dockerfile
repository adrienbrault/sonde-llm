# syntax=docker/dockerfile:1
# Static musl binary on distroless: no shell, no package manager, CA roots for HTTPS targets, runs as nonroot.
FROM rust:1-alpine AS build
RUN apk add --no-cache musl-dev
WORKDIR /src
COPY . .
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    cargo build --release --locked && cp target/release/sonde-llm /sonde-llm

FROM gcr.io/distroless/static-debian12:nonroot
COPY --from=build /sonde-llm /usr/local/bin/sonde-llm
ENTRYPOINT ["/usr/local/bin/sonde-llm"]
CMD ["--help"]
