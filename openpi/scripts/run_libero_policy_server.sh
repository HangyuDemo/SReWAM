#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-check}"
if [[ "$MODE" != "check" && "$MODE" != "start" ]]; then
    echo "Usage: $0 [check|start]" >&2
    exit 2
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON_BIN="${PYTHON_BIN:-$ROOT/.venv/bin/python}"
CONFIG_NAME="${CONFIG_NAME:-pi05_libero_vjepa_aux}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:?Set CHECKPOINT_DIR to a trained checkpoint step directory}"
PORT="${PORT:-8000}"
NUM_STEPS="${NUM_STEPS:-10}"
GPU_IDS="${GPU_IDS:-0}"
XLA_MEMORY_FRACTION="${XLA_MEMORY_FRACTION:-0.90}"

if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "OpenPI environment not found at $PYTHON_BIN" >&2
    exit 2
fi
if [[ "$CHECKPOINT_DIR" != gs://* && ! -d "$CHECKPOINT_DIR" ]]; then
    echo "Checkpoint directory not found: $CHECKPOINT_DIR" >&2
    exit 2
fi
if [[ ! "$NUM_STEPS" =~ ^[1-9][0-9]*$ ]]; then
    echo "NUM_STEPS must be a positive integer." >&2
    exit 2
fi

server_args=(
    "$ROOT/scripts/serve_policy.py"
    --env LIBERO
    --port "$PORT"
    --num-steps "$NUM_STEPS"
)
if [[ -n "${VJEPA_CHECKPOINT:-}" || -n "${VJEPA_SOURCE_ROOT:-}" ]]; then
    : "${VJEPA_CHECKPOINT:?Set VJEPA_CHECKPOINT to the frozen encoder weights}"
    : "${VJEPA_SOURCE_ROOT:?Set VJEPA_SOURCE_ROOT to the V-JEPA source checkout}"
    if [[ ! -f "$VJEPA_CHECKPOINT" || ! -d "$VJEPA_SOURCE_ROOT" ]]; then
        echo "V-JEPA weights or source directory is missing." >&2
        exit 2
    fi
    server_args+=(--vjepa-checkpoint "$VJEPA_CHECKPOINT" --vjepa-source-root "$VJEPA_SOURCE_ROOT")
fi
server_args+=(
    policy:checkpoint
    --policy.config "$CONFIG_NAME"
    --policy.dir "$CHECKPOINT_DIR"
)

printf 'SERVER_COMMAND='
printf ' %q' "$PYTHON_BIN" "${server_args[@]}"
printf '\n'
if [[ "$MODE" == "check" ]]; then
    exit 0
fi

CUDA_VISIBLE_DEVICES="$GPU_IDS" \
XLA_PYTHON_CLIENT_MEM_FRACTION="$XLA_MEMORY_FRACTION" \
TF_FORCE_GPU_ALLOW_GROWTH=true \
PYTHONUNBUFFERED=1 \
    "$PYTHON_BIN" "${server_args[@]}"
