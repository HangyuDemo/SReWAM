#!/usr/bin/env bash
# One-denoise Clean5 evaluation: demo_randomized only, 100 episodes per task.
#SBATCH -J rw-clean5-6600-1d-rand
#SBATCH -p normal
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --constraint=h100
#SBATCH --gres=gpu:1
#SBATCH -c 2
#SBATCH --mem=96G
#SBATCH -t 16:00:00
#SBATCH -o slurm_logs/%x-%j.out
#SBATCH -e slurm_logs/%x-%j.err

set -euo pipefail

: "${OPENPI_ROOT:?Set OPENPI_ROOT to the external OpenPI checkout}"
SOURCE_SCRIPT="${SOURCE_SCRIPT:-${OPENPI_ROOT}/scripts/run_robotwin_clean5_step6600_fourdenoise.sbatch}"
cd "${OPENPI_ROOT}"
TEMP_SCRIPT="${SLURM_TMPDIR:-/tmp}/run_robotwin_clean5_step6600_one_denoise_randomized_${SLURM_JOB_ID}.sh"

[[ -f "${SOURCE_SCRIPT}" ]] || {
    echo "Missing source evaluation script: ${SOURCE_SCRIPT}" >&2
    exit 2
}

# Reuse the verified evaluator, changing only inference steps, setting, and the
# result namespace. This prevents overwriting the existing four-step results.
sed \
    -e 's/--num-steps 4/--num-steps 1/' \
    -e 's/num_inference_steps=4/num_inference_steps=1/' \
    -e 's/^settings=(demo_clean demo_randomized)$/settings=(demo_randomized)/' \
    -e 's/CHECKPOINT_ID="step6600_${SLURM_JOB_ID}"/CHECKPOINT_ID="step6600_1denoise_${SLURM_JOB_ID}"/' \
    "${SOURCE_SCRIPT}" > "${TEMP_SCRIPT}"

grep -q -- '--num-steps 1' "${TEMP_SCRIPT}"
grep -q '^settings=(demo_randomized)$' "${TEMP_SCRIPT}"
grep -q 'CHECKPOINT_ID="step6600_1denoise_' "${TEMP_SCRIPT}"
if grep -q '^settings=.*demo_clean' "${TEMP_SCRIPT}"; then
    echo "Refusing to run: demo_clean must not be enabled in the randomized job" >&2
    exit 2
fi

export EPISODES_PER_TASK=100
export EPISODE_SEED_OFFSET=0
echo "One-denoise RoboTwin Clean5: demo_randomized only; 5 tasks x 100 episodes; seed offset 0."
exec bash "${TEMP_SCRIPT}"
