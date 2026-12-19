#!/usr/bin/env bash
# Continue the randomized half of job 1159941 only; clean results are complete.
# A fresh policy-server process avoids carrying the previous long evaluation's
# websocket session into the randomized setting.
#SBATCH -J rw-clean5-6600-rand-4denoise
#SBATCH -p normal
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --constraint=h100
#SBATCH --gres=gpu:1
#SBATCH -c 2
#SBATCH --mem=96G
#SBATCH -t 3-00:00:00
#SBATCH -o slurm_logs/%x-%j.out
#SBATCH -e slurm_logs/%x-%j.err

set -euo pipefail

: "${OPENPI_ROOT:?Set OPENPI_ROOT to the external OpenPI checkout}"
SOURCE_SCRIPT="${SOURCE_SCRIPT:-${OPENPI_ROOT}/scripts/run_robotwin_clean5_step6600_fourdenoise.sbatch}"
cd "${OPENPI_ROOT}"
TEMP_SCRIPT="${SLURM_TMPDIR:-/tmp}/run_robotwin_clean5_step6600_randomized_${SLURM_JOB_ID}.sh"

[[ -f "${SOURCE_SCRIPT}" ]] || {
    echo "Missing source evaluation script: ${SOURCE_SCRIPT}" >&2
    exit 2
}

# Reuse the verified four-denoise pipeline but run only demo_randomized.
# The source script derives a new result directory from this job ID, so no
# existing demo_clean or partial output is overwritten.
sed 's/^settings=(demo_clean demo_randomized)$/settings=(demo_randomized)/' \
    "${SOURCE_SCRIPT}" > "${TEMP_SCRIPT}"

grep -q '^settings=(demo_randomized)$' "${TEMP_SCRIPT}" || {
    echo "Failed to restrict this continuation to demo_randomized" >&2
    exit 2
}
if grep -q '^settings=.*demo_clean' "${TEMP_SCRIPT}"; then
    echo "Refusing to run: demo_clean is still enabled in the generated script" >&2
    exit 2
fi

export EPISODES_PER_TASK=100
export EPISODE_SEED_OFFSET=0
echo "Continuing job 1159941: randomized only; five Clean5 tasks x 100 episodes; four denoising steps; first-denoise memory update."
echo "Results will use the new job-specific directory step6600_${SLURM_JOB_ID}; prior results remain untouched."
exec bash "${TEMP_SCRIPT}"
