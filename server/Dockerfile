# syntax=docker/dockerfile:1

FROM rust:1-trixie AS builder
WORKDIR /build

# Cache dependencies separately before copying src
COPY Cargo.toml Cargo.lock* ./
RUN mkdir -p src && echo "pub fn _dummy() {}" > src/lib.rs && echo "fn main() {}" > src/main.rs && cargo build --release || true

COPY src ./src
RUN find src -type f -exec touch {} + && cargo build --release --bin nt120-api-server

FROM debian:trixie-slim AS runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libstdc++6 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=builder /build/target/release/nt120-api-server /usr/local/bin/nt120-api-server

ENV BIND_ADDR=0.0.0.0:8080 \
    TFIDF_DIR=/app/models/tfidf \
    FASTTEXT_DIR=/app/models/fasttext \
    BAMIBERT_DIR=/app/models/bamibert \
    OOV_DATA_DIR=/app/data/oov \
    MALLOC_ARENA_MAX=2 \
    RUST_LOG=info

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8080/health || exit 1

CMD ["nt120-api-server"]
