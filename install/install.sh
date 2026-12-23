#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
APP_DIR="$REPO_DIR/edge-ai"
VENV_DIR="$APP_DIR/env"
REQUIREMENTS_FILE="$APP_DIR/requirements.txt"
APPLICATION_ID="rapidplankton"
MINIFORGE_VERSION="26.1.1-3"
MINIFORGE_BASE="$HOME/miniforge3"
MINIFORGE_PYTHON=""
INSTALLER_PATH=""
LOG_DIR="${XDG_STATE_HOME:-$HOME/.local/state}/rapid-plankton"
LOG_FILE=""
INTERACTIVE_TERMINAL=0

if [[ -t 0 ]]; then
    INTERACTIVE_TERMINAL=1
fi

log() {
    printf '%s\n' "$*"
}

die() {
    printf 'ERROR: %s\n' "$*" >&2
    exit 1
}

cleanup() {
    if [[ -n "$INSTALLER_PATH" ]]; then
        rm -f -- "$INSTALLER_PATH" || log "WARNING: Could not remove temporary installer $INSTALLER_PATH."
    fi
}

finish() {
    local status=$?
    trap - EXIT
    cleanup
    if (( status == 0 )); then
        log "Installer finished successfully."
    else
        log "Installer failed with exit status $status."
    fi
    log "Full installer log: $LOG_FILE"
    if (( INTERACTIVE_TERMINAL )); then
        printf 'Press Enter to close this terminal...'
        IFS= read -r _ || true
    fi
    exit "$status"
}

initialize_logging() {
    if ! command -v tee >/dev/null 2>&1; then
        printf 'ERROR: tee is required to save the installer log.\n' >&2
        exit 1
    fi
    if ! mkdir -p -- "$LOG_DIR"; then
        printf 'ERROR: Cannot create installer log directory: %s\n' "$LOG_DIR" >&2
        exit 1
    fi
    LOG_FILE="$LOG_DIR/install-$(date +%Y%m%d-%H%M%S)-$$.log"
    if ! touch -- "$LOG_FILE" || ! chmod 600 -- "$LOG_FILE"; then
        printf 'ERROR: Cannot create installer log file: %s\n' "$LOG_FILE" >&2
        exit 1
    fi
    exec > >(tee -a "$LOG_FILE") 2>&1
    trap finish EXIT
    log "Starting the RAPID Plankton installer."
    log "Repository root: $REPO_DIR"
    log "Application sources: $APP_DIR"
    log "Python environment: $VENV_DIR"
    log "Installer log: $LOG_FILE"
}

python_is_usable() {
    local python_path="$1"
    [[ -x "$python_path" ]] || return 1
    "$python_path" -c \
        'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' \
        >/dev/null 2>&1
}

find_existing_miniforge() {
    local candidate
    if python_is_usable "$MINIFORGE_BASE/bin/python"; then
        MINIFORGE_PYTHON="$MINIFORGE_BASE/bin/python"
        return 0
    fi
    for candidate in "$HOME"/miniforge3-*; do
        if python_is_usable "$candidate/bin/python"; then
            MINIFORGE_BASE="$candidate"
            MINIFORGE_PYTHON="$candidate/bin/python"
            return 0
        fi
    done
    return 1
}

ensure_miniforge() {
    local target_dir installer_url miniforge_arch system_arch
    system_arch="$(uname -m)"
    log "Checking platform architecture: $system_arch."
    case "$system_arch" in
        aarch64)
            miniforge_arch="aarch64"
            ;;
        *)
            die "This installer requires NVIDIA Jetson ARM64 Linux (aarch64)."
            ;;
    esac
    log "Checking for a usable Miniforge Python at $MINIFORGE_BASE..."
    if find_existing_miniforge; then
        log "Using Miniforge at $MINIFORGE_BASE."
        "$MINIFORGE_PYTHON" --version
        return
    fi
    target_dir="$MINIFORGE_BASE"
    if [[ -e "$target_dir" || -L "$target_dir" ]]; then
        target_dir="${MINIFORGE_BASE}-$(date +%Y%m%d-%H%M%S)"
        while [[ -e "$target_dir" || -L "$target_dir" ]]; do
            target_dir="${target_dir}-1"
        done
        log "The existing Miniforge directory is not usable; installing to $target_dir."
    fi
    installer_url="https://github.com/conda-forge/miniforge/releases/download/${MINIFORGE_VERSION}/Miniforge3-${MINIFORGE_VERSION}-Linux-${miniforge_arch}.sh"
    INSTALLER_PATH="$(mktemp "${TMPDIR:-/tmp}/miniforge-installer.XXXXXX.sh")"
    log "Downloading Miniforge..."
    if command -v curl >/dev/null 2>&1; then
        curl --fail --location --silent --show-error "$installer_url" --output "$INSTALLER_PATH"
    elif command -v wget >/dev/null 2>&1; then
        wget --quiet "$installer_url" --output-document="$INSTALLER_PATH"
    else
        die "curl or wget is required to download Miniforge."
    fi
    log "Installing Miniforge to $target_dir..."
    bash "$INSTALLER_PATH" -b -p "$target_dir"
    MINIFORGE_BASE="$target_dir"
    MINIFORGE_PYTHON="$MINIFORGE_BASE/bin/python"
    if ! python_is_usable "$MINIFORGE_PYTHON"; then
        die "Miniforge did not provide a working Python 3.11+ at $MINIFORGE_PYTHON."
    fi
    log "Verified Miniforge Python at $MINIFORGE_PYTHON."
    "$MINIFORGE_PYTHON" --version
}

test_environment() {
    local venv_python="$VENV_DIR/bin/python"
    (
        cd -- "$REPO_DIR" || exit 1
        log "Testing virtual-environment activation..."
        source "$VENV_DIR/bin/activate" || exit 1
        local active_python
        active_python="$(command -v python)"
        log "Activated Python command: $active_python"
        if [[ "$active_python" != "$venv_python" ]]; then
            log "ERROR: Expected $venv_python after activation, but found $active_python."
            exit 1
        fi
        python --version || exit 1
        python -m pip --version || exit 1
        log "Checking installed package requirements with pip check..."
        python -m pip check || exit 1

        local rcc_path
        rcc_path="$(command -v pyside6-rcc || true)"
        if [[ "$rcc_path" != "$VENV_DIR/bin/pyside6-rcc" || ! -x "$rcc_path" ]]; then
            log "ERROR: pyside6-rcc is missing from the activated environment or resolves outside it."
            log "Resolved pyside6-rcc: ${rcc_path:-not found}"
            exit 1
        fi
        log "Testing PySide6 resource compiler at $rcc_path..."
        "$rcc_path" --version || exit 1

        log "Checking imports used by the GUI and edge-AI application..."
        RAPID_PLANKTON_EXPECTED_VENV="$VENV_DIR" python - <<'PY' || exit 1
import importlib
import os
import sys
from pathlib import Path

print(f"Python executable: {sys.executable}")
print(f"Python environment prefix: {sys.prefix}")
expected_prefix = Path(os.environ["RAPID_PLANKTON_EXPECTED_VENV"]).resolve()
actual_prefix = Path(sys.prefix).resolve()
if actual_prefix != expected_prefix:
    raise SystemExit(f"Python is not running from the expected environment: {actual_prefix}")

modules = (
    "PySide6",
    "PySide6.QtWidgets",
    "numpy",
    "pandas",
    "PIL",
    "cv2",
    "torch",
    "torchvision",
    "sklearn",
    "matplotlib",
    "cartopy",
    "pyvips",
    "yaml",
    "azure.storage.blob",
    "azure.servicebus",
    "azure.identity",
    "tifffile",
    "scipy",
    "imutils",
    "exifread",
)

failures = []
for name in modules:
    try:
        module = importlib.import_module(name)
    except Exception as error:
        print(f"FAIL import {name}: {type(error).__name__}: {error}", file=sys.stderr)
        failures.append(name)
    else:
        version = getattr(module, "__version__", "available")
        location = getattr(module, "__file__", None)
        print(f"PASS import {name} ({version}) [{location or 'namespace package'}]")

try:
    importlib.import_module("gui.app")
except Exception as error:
    print(f"FAIL import gui.app: {type(error).__name__}: {error}", file=sys.stderr)
    failures.append("gui.app")
else:
    print("PASS import gui.app (GUI entry point)")

if failures:
    raise SystemExit(f"Import smoke tests failed: {', '.join(failures)}")

print("All Python import smoke tests passed.")
PY
    )
}

install_environment() {
    local venv_python="$VENV_DIR/bin/python"
    if [[ -L "$VENV_DIR" ]]; then
        printf 'ERROR: Refusing to replace virtual environment symlink: %s\n' "$VENV_DIR" >&2
        return 1
    fi
    if [[ -e "$VENV_DIR" ]]; then
        log "Removing existing virtual environment at $VENV_DIR..."
        rm -rf -- "$VENV_DIR" || return 1
    fi
    log "Creating virtual environment at $VENV_DIR..."
    "$MINIFORGE_PYTHON" -m venv "$VENV_DIR" || return 1
    log "Bootstrapping pip..."
    "$venv_python" -m ensurepip --upgrade || return 1
    "$venv_python" -m pip install --upgrade pip || return 1
    "$venv_python" -m pip --version || return 1
    log "Installing requirements..."
    "$venv_python" -m pip install -r "$REQUIREMENTS_FILE" || return 1
    test_environment || return 1
}

escape_desktop_exec_path() {
    local path="$1"
    path="${path//\\/\\\\}"
    path="${path//\"/\\\"}"
    path="${path//%/%%}"
    printf '%s' "$path"
}

create_desktop_launcher() {
    local applications_dir desktop_entry launcher_path escaped_launcher desktop_dir shortcut_path
    applications_dir="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
    desktop_entry="$applications_dir/$APPLICATION_ID.desktop"
    launcher_path="$SCRIPT_DIR/launch_edge_ai_gui.sh"
    escaped_launcher="$(escape_desktop_exec_path "$launcher_path")"
    log "Creating applications-menu launcher at $desktop_entry..."
    mkdir -p -- "$applications_dir"
    printf '[Desktop Entry]\nType=Application\nName=RAPID Plankton\nComment=Launch the RAPID Plankton GUI\nExec=/bin/bash "%s"\nTerminal=true\nCategories=Science;Education;\n' \
        "$escaped_launcher" > "$desktop_entry"
    chmod +x "$desktop_entry"
    if [[ ! -s "$desktop_entry" || ! -x "$desktop_entry" ]] ||
        ! grep -Fqx "Exec=/bin/bash \"$escaped_launcher\"" "$desktop_entry"; then
        die "Applications-menu launcher failed verification: $desktop_entry"
    fi
    if command -v desktop-file-validate >/dev/null 2>&1; then
        log "Validating applications-menu launcher format..."
        desktop-file-validate "$desktop_entry" || die "Invalid desktop launcher: $desktop_entry"
    else
        log "desktop-file-validate is not installed; checked the launcher file and Exec target directly."
    fi
    log "Applications-menu launcher saved at: $desktop_entry"
    if command -v xdg-user-dir >/dev/null 2>&1; then
        desktop_dir="$(xdg-user-dir DESKTOP 2>/dev/null || true)"
    else
        desktop_dir="$HOME/Desktop"
    fi
    if [[ -z "$desktop_dir" ]]; then
        desktop_dir="$HOME/Desktop"
    fi
    if [[ -d "$desktop_dir" ]]; then
        shortcut_path="$desktop_dir/$APPLICATION_ID.desktop"
        cp -- "$desktop_entry" "$shortcut_path"
        chmod +x "$shortcut_path"
        log "Desktop shortcut saved at: $shortcut_path"
    else
        log "No Desktop folder was found at $desktop_dir; the applications-menu launcher is still installed."
    fi

    if [[ -n "${DISPLAY:-}" || -n "${WAYLAND_DISPLAY:-}" ]]; then
        if command -v gtk-launch >/dev/null 2>&1; then
            log "Trying the installed start icon via gtk-launch (import-only smoke test)..."
            RAPID_PLANKTON_STARTUP_CHECK=1 gtk-launch "$APPLICATION_ID" ||
                die "Could not launch the applications-menu entry with gtk-launch."
        elif command -v gio >/dev/null 2>&1; then
            log "Trying the installed start icon via gio (import-only smoke test)..."
            RAPID_PLANKTON_STARTUP_CHECK=1 gio launch "$desktop_entry" ||
                die "Could not launch the applications-menu entry with gio."
        else
            log "gtk-launch and gio are unavailable; testing the saved launcher target directly."
            RAPID_PLANKTON_STARTUP_CHECK=1 /bin/bash "$launcher_path" ||
                die "The saved launcher target failed its startup smoke test."
        fi
        log "Start icon launch test passed."
    else
        log "No graphical session is available for a menu-click test; testing the saved launcher target directly."
        RAPID_PLANKTON_STARTUP_CHECK=1 /bin/bash "$launcher_path" ||
            die "The saved launcher target failed its startup smoke test."
        log "Start icon target smoke test passed."
    fi
}

initialize_logging

[[ -f "$REQUIREMENTS_FILE" ]] || die "Requirements file not found: $REQUIREMENTS_FILE"
[[ -f "$SCRIPT_DIR/launch_edge_ai_gui.sh" ]] || die "GUI launcher not found in $SCRIPT_DIR"
ensure_miniforge
if ! install_environment; then
    log "The first installation attempt failed; recreating the virtual environment and retrying once."
    install_environment
fi
create_desktop_launcher
printf 'Installation complete. Launch RAPID Plankton from the applications menu or run: bash %q\n' \
    "$SCRIPT_DIR/launch_edge_ai_gui.sh"
