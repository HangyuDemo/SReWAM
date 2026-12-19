#!/usr/bin/env bash
# Run two isolated LIBERO-Plus libero_10 shards inside job 1157791's H100
# allocation. Each shard has its own policy server and result journal.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="${OPENPI_ROOT:-${REPO_ROOT}/openpi}"
CONFIG_NAME="pi05_libero_ttt_wrapper_explicit_jepa_ttt_only"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-${ROOT}/checkpoints/${CONFIG_NAME}/libero_ttt_wrapper_explicit_gbs16/16000}"
OPENPI_PYTHON="${OPENPI_PYTHON:-${ROOT}/.venv/bin/python}"
EVAL_PYTHON="${EVAL_PYTHON:-${ROOT}/examples/libero/.venv-plus/bin/python}"
LIBERO_PLUS_ROOT="${LIBERO_PLUS_ROOT:-${ROOT}/data/libero-plus/LIBERO-plus}"
VJEPA_CHECKPOINT="${VJEPA_CHECKPOINT:-${ROOT}/data/weights/vjepa2/vjepa2_1_vitg_384.pt}"
VJEPA_SOURCE_ROOT="${VJEPA_SOURCE_ROOT:-${ROOT}/third_party/vjepa2}"
SERVER_READY_TIMEOUT_SECS=900
BASE_RUN_ID="pi05-liberoplus-step16000-we-one-denoise-1gpu4-r1-extra-1157791-$(date +%Y%m%dT%H%M%S)"

STARTS=(2119 2319)
ENDS=(2319 2519)
PORTS=(18774 18775)
LABELS=(2119-2319 2319-2519)
RUN_IDS=("${BASE_RUN_ID}-2119-2319" "${BASE_RUN_ID}-2319-2519")
RESULTS_ROOTS=("${ROOT}/data/libero-eval/${RUN_IDS[0]}" "${ROOT}/data/libero-eval/${RUN_IDS[1]}")
LOG_ROOTS=("${RESULTS_ROOTS[0]}/logs/libero_10" "${RESULTS_ROOTS[1]}/logs/libero_10")

export PYTHONPATH="${ROOT}/src:${ROOT}/packages/openpi-client/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export XLA_PYTHON_CLIENT_PREALLOCATE=false TF_FORCE_GPU_ALLOW_GROWTH=true
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset JAX_LOCAL_DEVICE_IDS JAX_PLATFORMS

cd "${ROOT}"
for path in "${OPENPI_PYTHON}" "${EVAL_PYTHON}" "${CHECKPOINT_DIR}/params" \
    "${CHECKPOINT_DIR}/assets" "${VJEPA_CHECKPOINT}" "${VJEPA_SOURCE_ROOT}" \
    "${LIBERO_PLUS_ROOT}/libero/libero/benchmark/task_classification.json"; do
    [[ -e "${path}" ]] || { echo "Missing required path: ${path}" >&2; exit 2; }
done

declare -a SERVER_PIDS=()
declare -a EVAL_PIDS=()
cleanup() {
    local pid
    for pid in "${EVAL_PIDS[@]:-}"; do
        [[ -n "${pid}" ]] && kill "${pid}" 2>/dev/null || true
    done
    for pid in "${SERVER_PIDS[@]:-}"; do
        [[ -n "${pid}" ]] && kill "${pid}" 2>/dev/null || true
    done
    for pid in "${SERVER_PIDS[@]:-}"; do
        [[ -n "${pid}" ]] && wait "${pid}" 2>/dev/null || true
    done
}
trap cleanup EXIT INT TERM

gpu_free_mib() {
    nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]'
}

start_server() {
    local idx="$1" port="${PORTS[$1]}" log_root="${LOG_ROOTS[$1]}"
    mkdir -p "${log_root}" "${RESULTS_ROOTS[$idx]}/runtime-config/libero_10"
    [[ ! -e "${RESULTS_ROOTS[$idx]}/plus-libero_10.jsonl" ]] || {
        echo "Refusing to overwrite existing shard journal: ${RESULTS_ROOTS[$idx]}/plus-libero_10.jsonl" >&2
        return 2
    }
    echo "Starting one-denoise policy server for shard ${LABELS[$idx]} on port ${port}"
    "${OPENPI_PYTHON}" scripts/serve_policy.py \
        --port "${port}" --num-steps 1 \
        --vjepa-checkpoint "${VJEPA_CHECKPOINT}" \
        --vjepa-source-root "${VJEPA_SOURCE_ROOT}" \
        policy:checkpoint --policy.config "${CONFIG_NAME}" --policy.dir "${CHECKPOINT_DIR}" \
        >"${log_root}/policy_server.log" 2>&1 &
    SERVER_PIDS[$idx]=$!

    for ((elapsed = 0; elapsed < SERVER_READY_TIMEOUT_SECS; elapsed += 2)); do
        if ! kill -0 "${SERVER_PIDS[$idx]}" 2>/dev/null; then
            tail -n 80 "${log_root}/policy_server.log" >&2 || true
            echo "Policy server for shard ${LABELS[$idx]} exited before becoming ready" >&2
            return 1
        fi
        if curl --silent --show-error --fail --max-time 2 "http://127.0.0.1:${port}/healthz" >/dev/null 2>&1; then
            echo "Policy server ready for shard ${LABELS[$idx]}"
            return 0
        fi
        sleep 2
    done
    tail -n 80 "${log_root}/policy_server.log" >&2 || true
    echo "Timed out waiting for policy server on port ${port}" >&2
    return 1
}

echo "Parent allocation: job=${SLURM_JOB_ID:-unknown} host=$(hostname) visible_gpus=${CUDA_VISIBLE_DEVICES:-unset}"
echo "Current GPU memory (MiB): used/free/total"
nvidia-smi --query-gpu=memory.used,memory.free,memory.total --format=csv,noheader
echo "Shard task ranges are inclusive/exclusive: [2119,2319) and [2319,2519); outputs are separate from job 1157791."

# Start the first server and confirm sufficient headroom before loading the second.
start_server 0
free_after_first="$(gpu_free_mib)"
echo "Free GPU memory after first added server: ${free_after_first} MiB"
if (( free_after_first < 22000 )); then
    echo "Less than 22 GiB remains; refusing to load a second model on this H100." >&2
    exit 3
fi
start_server 1
free_after_both="$(gpu_free_mib)"
echo "Free GPU memory after both added servers: ${free_after_both} MiB"
if (( free_after_both < 9000 )); then
    echo "Less than 9 GiB remains after startup; aborting before rollout to protect the existing evaluation." >&2
    exit 3
fi

for idx in 0 1; do
    (
        export LIBERO_PLUS_ROOT
        export LIBERO_CONFIG_PATH="${RESULTS_ROOTS[$idx]}/runtime-config/libero_10"
        export EVAL_PYTHON RUN_ID="${RUN_IDS[$idx]}" RESULTS_ROOT="${RESULTS_ROOTS[$idx]}"
        export RESULTS_PATH="${RESULTS_ROOTS[$idx]}/plus-libero_10.jsonl"
        export TASK_SUITE=libero_10 HOST=127.0.0.1 PORT="${PORTS[$idx]}"
        export TASK_START="${STARTS[$idx]}" TASK_END="${ENDS[$idx]}"
        export NUM_TASK_SHARDS=1 TASK_SHARD_ID=0
        export REPLAN_STEPS=8 SAVE_VIDEO=0 EVAL_GPU=0 RESUME=0
        exec bash scripts/run_libero_evaluation.sh plus
    ) >"${LOG_ROOTS[$idx]}/evaluator.log" 2>&1 &
    EVAL_PIDS[$idx]=$!
    echo "Started shard [${STARTS[$idx]},${ENDS[$idx]}) pid=${EVAL_PIDS[$idx]} journal=${RESULTS_ROOTS[$idx]}/plus-libero_10.jsonl"
done

status=0
for idx in 0 1; do
    if wait "${EVAL_PIDS[$idx]}"; then
        count="$(jq -s '[.[] | select(has("success") and has("task_id"))] | length' "${RESULTS_ROOTS[$idx]}/plus-libero_10.jsonl")"
        successes="$(jq -s '[.[] | select(has("success") and has("task_id") and .success == true)] | length' "${RESULTS_ROOTS[$idx]}/plus-libero_10.jsonl")"
        echo "Completed shard [${STARTS[$idx]},${ENDS[$idx]}): ${successes}/${count} successes; summary: ${LOG_ROOTS[$idx]}/evaluator.log"
        if [[ "${count}" != 200 ]]; then
            echo "Shard ${LABELS[$idx]} recorded ${count}/200 episodes" >&2
            status=1
        fi
    else
        rc=$?
        echo "Shard ${LABELS[$idx]} failed with exit status ${rc}; see ${LOG_ROOTS[$idx]}/evaluator.log" >&2
        status=1
    fi
done

echo "Both shard processes have ended; cleaning up their policy servers."
exit "${status}"
