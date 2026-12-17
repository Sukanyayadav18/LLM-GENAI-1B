#!/usr/bin/env bash
# V4 Clinical Protocol Lookup - Linux launcher.
# Usage: ./run_chat_linux.sh [web|cli|check|help] [extra chat_app.py options]
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

if [[ -n "${PYTHON:-}" ]]; then
  PYTHON_BIN="${PYTHON}"
elif [[ -x ".venv/bin/python" ]]; then
  PYTHON_BIN=".venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python)"
else
  echo "Python was not found on PATH." >&2
  echo "Install Python 3.10 or newer, or set PYTHON=/path/to/python3." >&2
  exit 127
fi

export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8

usage() {
  cat <<'EOF'
Usage:
  ./run_chat_linux.sh                    (browser UI, default)
  ./run_chat_linux.sh web                (browser UI)
  ./run_chat_linux.sh cli                (terminal chat)
  ./run_chat_linux.sh check              (dependency/adapter check)

Extra options follow the mode, for example:
  ./run_chat_linux.sh cli --mode base --device cpu --precision fp32
  ./run_chat_linux.sh web --port 8080 --no-open

Environment: set PYTHON=/path/to/python3 to override Python discovery.
On a headless server use --no-open and connect to the printed localhost URL.
EOF
}

mode="web"
if [[ $# -gt 0 ]]; then
  case "$1" in
    web|cli|check)
      mode="$1"
      shift
      ;;
    help|-h|--help)
      usage
      exit 0
      ;;
    -*)
      # Allow bare chat_app.py options after the launcher; default to web UI.
      ;;
    *)
      echo "Unknown mode: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
fi

case "$mode" in
  web)
    echo "Starting browser chat UI. Press Ctrl+C to stop it."
    exec "$PYTHON_BIN" chat_app.py "$@"
    ;;
  cli)
    echo "Starting terminal chat. Type /help for commands and /exit to quit."
    exec "$PYTHON_BIN" chat_app.py --cli "$@"
    ;;
  check)
    exec "$PYTHON_BIN" chat_app.py --check "$@"
    ;;
esac
