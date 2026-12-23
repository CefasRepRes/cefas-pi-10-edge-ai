#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
APP_DIR="$REPO_DIR/edge-ai"
VENV_DIR="$APP_DIR/env"

if [[ ! -f "$VENV_DIR/bin/activate" ]]; then
    printf 'ERROR: Python environment is missing at %s. Run install/install.sh first.\n' "$VENV_DIR" >&2
    exit 1
fi

cd -- "$REPO_DIR"
source "$VENV_DIR/bin/activate"
if [[ "$(command -v python)" != "$VENV_DIR/bin/python" ]]; then
    printf 'ERROR: Activated Python does not resolve to %s.\n' "$VENV_DIR/bin/python" >&2
    exit 1
fi

if [[ "${1:-}" == "--check" || "${RAPID_PLANKTON_STARTUP_CHECK:-}" == "1" ]]; then
    printf 'Checking RAPID Plankton GUI imports with %s...\n' "$(command -v python)"
    exec python -c 'import gui.app; print("RAPID Plankton GUI imports passed.")'
fi

exec python -m gui.app
