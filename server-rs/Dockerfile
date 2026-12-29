# Multi-stage portable build for KWhale v3 Rust server (`kwhale-server`).
# Set LOCAL_CONNECTORS=1 when building with private gitignored `crates/kwhale-connectors-local`.
FROM rust:1-bookworm AS builder
ARG LOCAL_CONNECTORS=0
WORKDIR /src/server-rs
COPY server/app/schema.sql /src/server/app/schema.sql
COPY server-rs/ /src/server-rs/
RUN set -eu; \
    FEATURES=""; \
    if [ "${LOCAL_CONNECTORS}" = "1" ]; then FEATURES="--features local-connectors"; fi; \
    CARGO_BUILD_JOBS=4 cargo build --release -p kwhale-server ${FEATURES} \
    && cp target/release/kwhale-server /usr/local/bin/kwhale-server

FROM debian:bookworm-slim AS runtime
ARG INSTALL_YTDLP=1
ARG INSTALL_BUN=0
ARG BUN_ALL_PROXY=

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      curl \
      ffmpeg \
      flac \
      fonts-dejavu-core \
      libchromaprint-tools \
      python3 \
      python3-venv \
      unzip \
    && python3 -m venv /opt/kwhale-shazam-venv \
    && /opt/kwhale-shazam-venv/bin/pip install --no-cache-dir shazamio aiohttp-socks \
    && if [ "${INSTALL_YTDLP}" = "1" ]; then \
         curl -fsSL "https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp" -o /usr/local/bin/yt-dlp \
         && chmod 0755 /usr/local/bin/yt-dlp; \
       fi \
    && if [ "${INSTALL_BUN}" = "1" ]; then \
         ALL_PROXY="${BUN_ALL_PROXY}" curl -fsSL https://bun.sh/install | ALL_PROXY="${BUN_ALL_PROXY}" bash -s "bun-v1.2.23" \
         && ln -s /root/.bun/bin/bun /usr/local/bin/bun; \
       fi \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

COPY --from=builder /usr/local/bin/kwhale-server /usr/local/bin/kwhale-server
COPY server-rs/scripts/kwhale-shazam /usr/local/bin/kwhale-shazam
RUN chmod 0755 /usr/local/bin/kwhale-shazam

RUN useradd --create-home --uid 10001 kwhale
USER kwhale
WORKDIR /home/kwhale

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=5 \
    CMD curl -fsS -m 3 http://127.0.0.1:8000/v1/health >/dev/null || exit 1

CMD ["kwhale-server", "api"]
