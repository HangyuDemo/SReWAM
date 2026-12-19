# SReWAM: JEPA-Written TTT-Memory for One-Step World-Action Models

Hang Yu, Wenrui Bao, Kunyang Li, Anh Dao, Yuzhang Shang, and Mubarak Shah

[Paper (arXiv:2611.36798)](https://arxiv.org/abs/2611.36798)

![SReWAM architecture: the action expert reads updated TTT memory written from current V-JEPA features](docs/assets/srewam_architecture.png)

SReWAM adds persistent test-time training (TTT) memory to a pretrained world-action model. In the
primary Wrapper-Explicit (WE) recipe, current V-JEPA features supply the keys and values for a
self-supervised MSE update to a fast-weight MLP. After attention, the proprioceptive state, register,
and action tokens query the updated MLP. A channel-wise gated residual returns the readout to those
tokens before the feed-forward operation.

Four wrappers at DiT blocks 4, 8, 12, and 16 (one-based) reduce the number of trainable memory parameters.
The update runs once per observation, on the first denoising evaluation. Four-step inference reuses the
updated weights and the observation's rotary position in the three later evaluations. Fast-weight offsets
and position counters carry across policy calls in an episode and reset at its boundary.

## Implementation scope

This repository implements the paper's JEPA-WAM backbone and four TTT configurations, with training on
LIBERO RLDS and one- or four-step evaluation on LIBERO and LIBERO-Plus. It also includes an alternate
[LIBERO-Mem training recipe](docs/libero_mem_training.md) and the static visual adapter baseline.
The JEPA-adapted π₀.₅ implementation, full RoboTwin evaluator, and hardware-control stack require
external code. The retained OpenPI and RoboTwin launchers call external scripts via `OPENPI_ROOT`.

## Installation

Use Linux with NVIDIA CUDA 12.1 and Python 3.10. The dependency pins follow the upstream training setup.
Install PyTorch before building FlashAttention, which requires the CUDA toolkit and a compiler.

```bash
git clone https://github.com/HangyuDemo/SReWAM.git
cd SReWAM
conda create -n srewam python=3.10.16 -y
conda activate srewam
python -m pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install --no-build-isolation -r requirements.txt
python -m pip install -e .
python -m pip check
```

The distribution is `srewam`. Python imports continue to use `prismatic`.

## Pretrained backbones

Download the official Qwen2.5-0.5B text base model (Transformers architecture `qwen2`) and the V-JEPA
2.1 ViT-L/16 384px encoder. The VLM and initial policy below are upstream JEPA-WAM weights. A trained
SReWAM checkpoint must come from a compatible local training run or a separately supplied artifact.
See [checkpoint layout and legacy metadata migration](docs/checkpoints.md).

```bash
export ASSET_ROOT="$PWD/jepa_wam_assets"
export QWEN_PATH="${ASSET_ROOT}/Qwen2.5-0.5B"
export VJEPA_CKPT="${ASSET_ROOT}/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt"
hf download Qwen/Qwen2.5-0.5B --local-dir "${QWEN_PATH}"
mkdir -p "$(dirname "${VJEPA_CKPT}")"
wget -O "${VJEPA_CKPT}" https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt

VLM_RUN='checkpoints/pretrained_vlm/prism-qwen25-vjepa21-vitl-384px+0_5b+stage-finetune+x7'
POLICY_RUN='checkpoints/libero/jepavla-qwen25-vjepa-224px+0_5b+mx-libero-90+n1+b32+x7--visual-cosine-projector-allviews--20260723_232305'
POLICY_FILE='checkpoints/step-040000-epoch-37-loss=0.0262.pt'
hf download CokeAnd1ce/JEPA_WAM \
  "${VLM_RUN}/config.json" "${VLM_RUN}/checkpoints/latest-checkpoint.pt" \
  "${POLICY_RUN}/config.json" "${POLICY_RUN}/dataset_statistics.json" \
  "${POLICY_RUN}/${POLICY_FILE}" --local-dir "${ASSET_ROOT}/JEPA_WAM"
export BASE_VLM_RUN="${ASSET_ROOT}/JEPA_WAM/${VLM_RUN}"
export R4_INITIAL_CHECKPOINT="${ASSET_ROOT}/JEPA_WAM/${POLICY_RUN}/${POLICY_FILE}"
```

## Dataset and simulator

Training uses the four no-op-filtered LIBERO suites in RLDS format. `LIBERO_DATA` must contain
`libero_spatial_no_noops`, `libero_object_no_noops`, `libero_goal_no_noops`, and `libero_10_no_noops`.

```bash
export LIBERO_DATA="$PWD/data/modified_libero_rlds"
hf download openvla/modified_libero_rlds --repo-type dataset --local-dir "${LIBERO_DATA}"
```

For LIBERO-Plus evaluation, install the simulator and its additional assets in a sibling checkout.
Follow the [LIBERO-Plus setup guide](https://github.com/sylvestf/LIBERO-plus) for rendering dependencies.

```bash
export LIBERO_PATH="$PWD/../LIBERO-plus"
git clone https://github.com/sylvestf/LIBERO-plus.git "${LIBERO_PATH}"
python -m pip install -e "${LIBERO_PATH}"
python -m pip install -r "${LIBERO_PATH}/extra_requirements.txt"
hf download Sylvest/LIBERO-plus assets.zip --repo-type dataset --local-dir "$PWD/data/libero_plus_assets"
unzip "$PWD/data/libero_plus_assets/assets.zip" -d "${LIBERO_PATH}/libero/libero"
```

## Train SReWAM

With the backbone paths above, launch the four-GPU TTT-only recipe. It freezes V-JEPA, the projector,
Qwen with its LoRA weights, and the pretrained action expert. Only the TTT components and introduced
register embeddings train. The default samples 16 observations from 128 frames, with stride 8,
eight-observation TBPTT segments, and global batch size 64.

```bash
WANDB_MODE=offline CUDA_VISIBLE_DEVICES=0,1,2,3 bash vla-scripts/train_srewam_round4.sh
```

| Variant | `R4_ARCH` | `R4_MEMORY_SOURCE` | DiT blocks |
| --- | --- | --- | --- |
| Wrapper-Explicit (WE) | `wrapper` | `jepa_current` | 4, 8, 12, 16 |
| Wrapper-Implicit (WI) | `wrapper` | `action_tokens` | 4, 8, 12, 16 |
| Inline-Explicit (IE) | `inline` | `jepa_current` | All 16 |
| Inline-Implicit (II) | `inline` | `action_tokens` | All 16 |

The implicit variants write keys and values from the full post-attention DiT sequence. All four recipes
use 16 learnable registers and select state, register, and action tokens for retrieval. Set `DRY_RUN=1`
to inspect the command, or set `R4_RUN_ID` to a saved run's name to resume from `latest-checkpoint.pt`.
The base-policy launcher is `bash vla-scripts/run_visual_cosine_primary.sh`.
The standalone static baseline uses `bash vla-scripts/train_static_visual_adapter_round4.sh`.

## Evaluate a trained checkpoint

Choose the actual `best-validation-checkpoint.pt` or `latest-checkpoint.pt` from your local run.
Keep its `config.json` and `dataset_statistics.json` in the run directory. For one-step inference on
the four LIBERO-Plus suites, use the checkpoint's eight-action rollout stride.

```bash
export SREWAM_CHECKPOINT=/path/to/run/checkpoints/best-validation-checkpoint.pt
CUDA_VISIBLE_DEVICES=0 FM_NUM_INFERENCE_TIMESTEPS=1 TTT_INFERENCE_MEMORY_UPDATE=first_denoise \
  bash vla-scripts/libero_plus_ttt.sh "${SREWAM_CHECKPOINT}" all all 1
```

Use `FM_NUM_INFERENCE_TIMESTEPS=4` for four-step inference on the same checkpoint. The default fixed
observation position matches the paper. `TTT_INFERENCE_FIXED_OBSERVATION_POSITION=0` selects the legacy
query-position behavior and `TTT_INFERENCE_MEMORY_UPDATE=all_denoise` selects the extra-write ablation.
`TTT_INFERENCE_SLOW_ONLY=1` disables online updates and state carry. For a small smoke run use
`MAX_TASKS=1 MAX_EPISODE_STEPS=1` with `libero_spatial all 1`. For the upstream baseline, run
`bash vla-scripts/libero_plus.sh "${R4_INITIAL_CHECKPOINT}" all all 1`.

LIBERO-Plus summary JSON records the denoising protocol. For an interrupted run, reuse the same
`RESULT_ROOT` with `RESUME=1` and the original inference settings. Start a fresh fixed-position run
if an older summary lacks protocol metadata.

For standard LIBERO, install the [standard simulator](https://github.com/Lifelong-Robot-Learning/LIBERO)
and set `LIBERO_PATH` for that invocation. Use separate environments for the two simulator checkouts.

```bash
LIBERO_PATH=/path/to/LIBERO NUM_OPEN_LOOP_STEPS=8 FM_NUM_INFERENCE_TIMESTEPS=1 \
  bash vla-scripts/libero_standard.sh "${SREWAM_CHECKPOINT}" all 50
```

For programmatic inference, load a checkpoint with `prismatic.load_vla`, set
`model.action_head.num_inference_timesteps = 1`, and call `model.reset_ttt_memory()` before the
first `predict_action` call of each episode. Pass the two camera images, instruction, and proprioception
for each replanning observation. See the [inference wrapper](prismatic/models/vlas/openvla.py).
An H100 latency comparison is available via `vla-scripts/benchmark_jepa_we_spatial_latency.sh`.

## Paper results

Mean success rate (%) over seven LIBERO-Plus perturbation categories (paper Tables 1 and 3).
These are published measurements. A full simulator reproduction was outside the release verification.

| JEPA-WAM backbone | One step | Four steps |
| --- | ---: | ---: |
| JEPA-WAM baseline | 77.1 | 77.8 |
| SReWAM WE | **78.9** | **78.9** |
| SReWAM WI | 78.1 | 78.3 |
| SReWAM IE | 78.8 | 78.8 |
| SReWAM II | 78.3 | 78.5 |

For the separate JEPA-adapted π₀.₅ backbone, the paper reports a one-step increase from 85.3% to 86.0%.
The paper also reports 30/30 successful real-robot trials in the original setting and 10/10 under a
held-out tabletop appearance. [SReWAM paper](https://arxiv.org/abs/2611.36798)

## Repository map and verification

| Path | Contents |
| --- | --- |
| `prismatic/models/backbones/` | V-JEPA and Qwen backbones |
| `prismatic/models/flow_matching_head/` | DiT blocks, TTT wrappers, and fast-weight state |
| `prismatic/models/flow_gr00t_action_head.py` | Flow matching and denoising schedule |
| `prismatic/training/` | TTT training, TBPTT, checkpointing, and validation |
| `prismatic/vla/datasets/` | RLDS input and temporal windows |
| `vla-scripts/`, `experiments/robot/libero/` | Training launchers and LIBERO evaluation |
| `tests/`, `docs/` | Regression tests and implementation notes |

Run `python -m pytest -q` in the installed environment. The regressions cover explicit and implicit
memory inputs, memory update ordering, sparse placement, temporal state, checkpoint utilities, and
one- and four-step inference. The [technical notes](docs/README.md) describe additional configurations.

## Citation

```bibtex
@misc{yu2026srewam,
  title         = {{SReWAM}: {JEPA}-Written {TTT}-Memory for One-Step World-Action Models},
  author        = {Yu, Hang and Bao, Wenrui and Li, Kunyang and Dao, Anh and Shang, Yuzhang and Shah, Mubarak},
  year          = {2026},
  eprint        = {2611.36798},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2611.36798}
}
```

## Acknowledgments

This work builds on [JEPA-WAM](https://spritewithoutice.github.io/JEPA_WAM/),
[V-JEPA 2](https://github.com/facebookresearch/vjepa2), [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-0.5B),
[Prismatic VLMs](https://github.com/TRI-ML/prismatic-vlms), [OpenVLA](https://github.com/openvla/openvla),
and [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus). See [LICENSE](LICENSE) for the code license.
