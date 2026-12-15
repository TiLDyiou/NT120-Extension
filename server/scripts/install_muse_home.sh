#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

chmod +x "$BASE_DIR/ensure_up.sh" "$BASE_DIR/watchdog.sh"
if [[ -f "$BASE_DIR/bin/nt120-api-server" ]]; then
  chmod +x "$BASE_DIR/bin/nt120-api-server"
else
  echo "ERROR: $BASE_DIR/bin/nt120-api-server not found"
  exit 1
fi

if [[ ! -f "$BASE_DIR/.env" ]]; then
  echo "ERROR: $BASE_DIR/.env not found (copy .env.example and set API_KEY + RELAY_URL + RELAY_SECRET)"
  exit 1
fi

if [[ -f "$BASE_DIR/models/exported_model_bamibert/model.onnx.data" ]]; then
  chmod 644 "$BASE_DIR/models/exported_model_bamibert/model.onnx.data" || true
fi

# 1. Install systemd --user unit inside $HOME (survives Muse VM replacement)
USER_SYSTEMD_DIR="$HOME/.config/systemd/user"
if mkdir -p "$USER_SYSTEMD_DIR" 2>/dev/null; then
  cat > "$USER_SYSTEMD_DIR/nt120-api.service" <<EOF
[Unit]
Description=NT120 Comment Classifier API + Relay
After=network-online.target

[Service]
Type=simple
WorkingDirectory=$BASE_DIR
ExecStart=$BASE_DIR/watchdog.sh
Restart=always
RestartSec=3
MemoryMax=5500M

[Install]
WantedBy=default.target
EOF
  if command -v systemctl >/dev/null 2>&1; then
    systemctl --user daemon-reload >/dev/null 2>&1 || true
    systemctl --user enable nt120-api.service >/dev/null 2>&1 || true
  fi
fi

# 2. Add idempotent shell hook in ~/.bashrc and ~/.profile (triggers recovery on first login/shell)
HOOK_MARKER="# NT120_AUTO_RECOVER"
HOOK_LINE="[ -x \"$BASE_DIR/ensure_up.sh\" ] && \"$BASE_DIR/ensure_up.sh\" --quiet >/dev/null 2>&1 & $HOOK_MARKER"

for rc in "$HOME/.bashrc" "$HOME/.profile"; do
  touch "$rc"
  if ! grep -Fq "$HOOK_MARKER" "$rc"; then
    printf '\n%s\n' "$HOOK_LINE" >> "$rc"
    echo "Added auto-recovery hook to $rc"
  fi
done

# 3. Start and verify now
"$BASE_DIR/ensure_up.sh"

PORT_VAL="8080"
set -a
# shellcheck disable=SC1091
source "$BASE_DIR/.env"
set +a
PORT_VAL="${PORT:-8080}"
curl --noproxy '*' -fsS "http://127.0.0.1:${PORT_VAL}/health" && echo ""
