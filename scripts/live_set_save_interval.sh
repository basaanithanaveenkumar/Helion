#!/usr/bin/env bash
# Update Trainer.config.save_every_steps in a live single-GPU Helion run via gdb.
# WARNING: gdb live-injection can deadlock/crash a CUDA process if attached mid-lock.
# For runs started on current main (PR #85+), prefer `kill -USR1 <PID>` instead.
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "Usage: $0 <TRAINING_PID> [SAVE_EVERY_STEPS=1000]" >&2
  exit 1
fi

PID="$1"
TARGET_INTERVAL="${2:-1000}"

if ! [[ "${TARGET_INTERVAL}" =~ ^[0-9]+$ ]] || [[ "${TARGET_INTERVAL}" -lt 1 ]]; then
  echo "ERROR: SAVE_EVERY_STEPS must be a positive integer, got '${TARGET_INTERVAL}'." >&2
  exit 1
fi

SUDO=""
if [[ "${EUID}" -ne 0 ]] && command -v sudo >/dev/null 2>&1; then
  SUDO="sudo"
fi

if ! command -v gdb >/dev/null 2>&1; then
  echo "Installing gdb..."
  ${SUDO} apt-get update && ${SUDO} apt-get install -y gdb
fi

HOOK_SCRIPT="/tmp/helion_set_save_interval.py"
LOG_PATH="/tmp/helion_live_save.log"

cat > "${HOOK_SCRIPT}" <<PYEOF
import gc
from pathlib import Path

log_path = Path("${LOG_PATH}")
try:
    from helion.training.engine.trainer import Trainer
    updated = False
    for obj in gc.get_objects():
        if isinstance(obj, Trainer):
            old_val = obj.config.save_every_steps
            obj.config.save_every_steps = ${TARGET_INTERVAL}
            msg = f"[helion-live] Updated save_every_steps: {old_val} -> ${TARGET_INTERVAL}"
            print(msg, flush=True)
            log_path.write_text(msg + "\n", encoding="utf-8")
            updated = True
            break
    if not updated:
        msg = "[helion-live] ERROR: No active Trainer instance found in memory."
        print(msg, flush=True)
        log_path.write_text(msg + "\n", encoding="utf-8")
except Exception as exc:
    msg = f"[helion-live] ERROR: {type(exc).__name__}: {exc}"
    print(msg, flush=True)
    log_path.write_text(msg + "\n", encoding="utf-8")
PYEOF

echo "[helion-live] Attaching to PID=${PID} to set save_every_steps=${TARGET_INTERVAL}..."
${SUDO} gdb -p "${PID}" -batch \
  -ex 'call ((int (*)())PyGILState_Ensure)()' \
  -ex "call ((int (*)(const char *))PyRun_SimpleString)(\"exec(open('${HOOK_SCRIPT}').read(), {})\")" \
  -ex 'call ((void (*)(int))PyGILState_Release)($1)'

echo "[helion-live] Check result log (if containerized, run inside container if needed):"
cat "${LOG_PATH}" 2>/dev/null || echo "(Check ${LOG_PATH} inside the container if using Docker.)"
