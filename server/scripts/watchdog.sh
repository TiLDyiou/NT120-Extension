#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$BASE_DIR/run" "$BASE_DIR/logs" "$BASE_DIR/data/oov"

exec 8>"$BASE_DIR/run/watchdog.lock"
if ! flock -n 8; then
  exit 0
fi

echo $$ > "$BASE_DIR/run/watchdog.pid"

# Keep any system HTTP_PROXY / HTTPS_PROXY already set by Muse VM, then load .env
SYS_HTTP_PROXY="${HTTP_PROXY:-}"
SYS_HTTPS_PROXY="${HTTPS_PROXY:-}"
SYS_http_proxy="${http_proxy:-}"
SYS_https_proxy="${https_proxy:-}"

if [[ -f "$BASE_DIR/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$BASE_DIR/.env"
  set +a
fi

[[ -n "$SYS_HTTP_PROXY" ]] && export HTTP_PROXY="$SYS_HTTP_PROXY"
[[ -n "$SYS_HTTPS_PROXY" ]] && export HTTPS_PROXY="$SYS_HTTPS_PROXY"
[[ -n "$SYS_http_proxy" ]] && export http_proxy="$SYS_http_proxy"
[[ -n "$SYS_https_proxy" ]] && export https_proxy="$SYS_https_proxy"

export BIND_ADDR="${BIND_ADDR:-127.0.0.1:${PORT:-8080}}"
export TFIDF_DIR="${TFIDF_DIR:-$BASE_DIR/artifacts_runtime/tfidf}"
export FASTTEXT_DIR="${FASTTEXT_DIR:-$BASE_DIR/artifacts_runtime/fasttext}"
export BAMIBERT_DIR="${BAMIBERT_DIR:-$BASE_DIR/models/exported_model_bamibert}"
export FASTTEXT_IDX_PATH="${FASTTEXT_IDX_PATH:-$BASE_DIR/artifacts_runtime/fasttext/cc.vi.300.idx}"
export FASTTEXT_BIN_PATH="${FASTTEXT_BIN_PATH:-$BASE_DIR/fasttext_bin/cc.vi.300.bin}"
export OOV_DATA_DIR="${OOV_DATA_DIR:-$BASE_DIR/data/oov}"
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
export RUST_LOG="${RUST_LOG:-info}"

CHILD_PID=""
STOPPING=0

handle_stop() {
  STOPPING=1
  if [[ -n "$CHILD_PID" ]] && kill -0 "$CHILD_PID" 2>/dev/null; then
    kill -TERM "$CHILD_PID" 2>/dev/null || true
    wait "$CHILD_PID" 2>/dev/null || true
  fi
  rm -f "$BASE_DIR/run/watchdog.pid"
  exit 0
}
trap handle_stop SIGTERM SIGINT

rotate_log() {
  local log_file="$BASE_DIR/logs/server.log"
  if [[ -f "$log_file" ]]; then
    local sz
    sz="$(wc -c < "$log_file" 2>/dev/null || echo 0)"
    if [[ "$sz" -gt 20971520 ]]; then
      mv -f "$log_file" "${log_file}.1"
    fi
  fi
}

while [[ "$STOPPING" -eq 0 ]]; do
  rotate_log
  "$BASE_DIR/bin/nt120-api-server" >> "$BASE_DIR/logs/server.log" 2>&1 &
  CHILD_PID=$!
  echo "$CHILD_PID" > "$BASE_DIR/run/server.pid"

  set +e
  wait "$CHILD_PID"
  EXIT_CODE=$?
  set -e
  CHILD_PID=""
  rm -f "$BASE_DIR/run/server.pid"

  if [[ "$STOPPING" -ne 0 ]]; then
    break
  fi
  printf '[%s] nt120-api-server exited with code %s; restarting in 3s...\n' \
    "$(date '+%F %T')" "$EXIT_CODE" >> "$BASE_DIR/logs/recovery.log"
  sleep 3
done
