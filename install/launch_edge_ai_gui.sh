#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
APP_DIR="$REPO_DIR/edge-ai"

cd "$REPO_DIR"
source "$APP_DIR/env/bin/activate"
exec python -m gui.app