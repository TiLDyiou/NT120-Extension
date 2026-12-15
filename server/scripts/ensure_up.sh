#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
QUIET=0
if [[ "${1:-}" == "--quiet" ]]; then
  QUIET=1
fi

log() {
  if [[ "$QUIET" -eq 0 ]]; then
    printf '[%s] %s\n' "$(date '+%F %T')" "$*"
  fi
  mkdir -p "$BASE_DIR/logs"
  printf '[%s] %s\n' "$(date '+%F %T')" "$*" >> "$BASE_DIR/logs/recovery.log"
}

mkdir -p "$BASE_DIR/run" "$BASE_DIR/logs" "$BASE_DIR/data/oov"

# Load PORT from .env without overriding system proxy variables
PORT_VAL="8080"
if [[ -f "$BASE_DIR/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$BASE_DIR/.env"
  set +a
  PORT_VAL="${PORT:-8080}"
fi

HEALTH_URL="http://127.0.0.1:${PORT_VAL}/health"

install_user_crontab() {
  [[ "${NT120_SKIP_CRON:-0}" == "1" ]] && return 0
  command -v crontab >/dev/null 2>&1 || return 0
  local marker="# NT120_ENSURE_UP"
  local line="*/2 * * * * $BASE_DIR/ensure_up.sh --quiet $marker"
  local current
  current="$(crontab -l 2>/dev/null || true)"
  if ! printf '%s\n' "$current" | grep -Fq "$marker"; then
    { printf '%s\n' "$current" | grep -v '^$'; printf '%s\n' "$line"; } | crontab - 2>/dev/null || true
    log "Restored user crontab watchdog entry"
  fi
}

# Serialize recovery invocations cleanly via flock
exec 9>"$BASE_DIR/run/ensure_up.lock"
if ! flock -w 20 9; then
  exit 0
fi

# Fast path (< 50 ms): if healthcheck responds 200 OK, ensure crontab & exit
if curl --noproxy '*' -fsS --max-time 2 "$HEALTH_URL" >/dev/null 2>&1; then
  install_user_crontab
  exit 0
fi

if [[ ! -x "$BASE_DIR/bin/nt120-api-server" ]]; then
  log "ERROR: missing executable $BASE_DIR/bin/nt120-api-server"
  exit 1
fi

# Start or restart watchdog loop cleanly
if [[ -f "$BASE_DIR/run/watchdog.pid" ]]; then
  OLD_WD="$(cat "$BASE_DIR/run/watchdog.pid" 2>/dev/null || true)"
  if [[ -n "$OLD_WD" ]] && kill -0 "$OLD_WD" 2>/dev/null; then
    kill "$OLD_WD" 2>/dev/null || true
    sleep 1
  fi
fi

log "Starting NT120 server watchdog in $BASE_DIR ..."
nohup "$BASE_DIR/watchdog.sh" >/dev/null 2>&1 < /dev/null &

for _ in $(seq 1 50); do
  if curl --noproxy '*' -fsS --max-time 2 "$HEALTH_URL" >/dev/null 2>&1; then
    install_user_crontab
    log "Recovery OK: $HEALTH_URL is healthy"
    exit 0
  fi
  sleep 0.3
done

log "ERROR: server did not pass $HEALTH_URL within 15s (check $BASE_DIR/logs/server.log)"
exit 1
