# SReWAM on OpenPI / π₀.₅

[GitHub repository](https://github.com/HangyuDemo/SReWAM) · [Main README](../README.md) ·
[SReWAM paper](https://arxiv.org/abs/2611.36798)

This directory contains the JAX/Flax implementation of **SReWAM: JEPA-Written TTT-Memory for One-Step
World-Action Models** by Hang Yu, Wenrui Bao, Kunyang Li, Anh Dao, Yuzhang Shang, and Mubarak Shah.
It runs independently of the [JEPA-WAM / Prismatic implementation](../README.md#jepa-wam--prismatic)
and uses OpenPI model configs, LeRobot datasets, Orbax checkpoints, and WebSocket clients.

## Installation

Use Linux with NVIDIA CUDA 12, Python 3.11, Git LFS, `uv`, and FFmpeg with its development libraries.
The nested `pyproject.toml` and `uv.lock` manage the policy environment and local `openpi-client` workspace
package. Run OpenPI commands from `SReWAM/openpi` to resolve the default asset and data paths.

```bash
git clone https://github.com/HangyuDemo/SReWAM.git
cd SReWAM/openpi
GIT_LFS_SKIP_SMUDGE=1 uv sync --locked --python 3.11
uv run scripts/train.py --help
uv run scripts/serve_policy.py --help
```

RoboTwin and LIBERO use separate simulator environments. Install the external simulator and assets
for the chosen benchmark. [Docker setup](docs/docker.md) also describes the nested Compose build contexts.
Upstream baseline examples remain in [examples/](examples/) and the [OpenPI project](https://github.com/Physical-Intelligence/openpi).

## Architecture

OpenPI retains π₀.₅'s SigLIP/PaliGemma image and language prefix. Its 18-block Gemma action expert
uses a suffix with state, 16 registers, learned future tokens, and action tokens. After attention,
each enabled TTT layer updates a separate fast-weight GELU MLP using a self-supervised K/V MSE, then
reads it with policy queries. The state, register, and action tokens receive the channel-wise gated
residual before the block FFN. The explicit route gets normalized current V-JEPA ViT-g tokens
(1408 channels) from a separate frozen encoder. The implicit route uses the post-attention suffix,
including future tokens, for K/V. The frozen future-frame target supervises the auxiliary JEPA predictor.

| Route | Config segment | Action-expert blocks, one-based | Memory input |
| --- | --- | --- | --- |
| WE | `wrapper_explicit_jepa` | 4, 8, 12, 16 | Current V-JEPA |
| WI | `wrapper_implicit_full` | 4, 8, 12, 16 | Post-attention suffix |
| IE | `inline_explicit_jepa` | All 18 | Current V-JEPA |
| II | `inline_implicit_full` | All 18 | Post-attention suffix |

Wrapper mode allocates slow parameters across the scanned 18-block stack and keeps fast state for
four enabled blocks. The default schedule writes and reads on the first denoising evaluation. Later
evaluations read the committed fast weights at the same observation RoPE position. The state and
counter persist per policy instance and reset for a new episode. [TTT implementation details](README_TTT.md)

## Checkpoint preparation

| Input | Purpose |
| --- | --- |
| `gs://openpi-assets/checkpoints/pi05_base` | Official π₀.₅ base weights for training the JEPA stage |
| A trained `pi05_libero_vjepa_aux` step | Initialize the LIBERO SReWAM TTT stage from `STEP/params` |
| A trained SReWAM step | Serve from the step directory containing `params/` and `assets/`, with the training config name |
| V-JEPA 2.1 ViT-g/384 | Frozen teacher for JEPA targets, online explicit training, and explicit SReWAM rollout |

Keep the checkpoint's `assets/<asset_id>/norm_stats.json` with its `params` directory. For training
resumption, retain the Orbax `train_state` as well. The [upstream JEPA-WAM model collection](https://huggingface.co/CokeAnd1ce/JEPA_WAM)
and [JEPA training guide](README_JEPAWAM.md) describe the auxiliary backbone stage. This repository
does not list downloadable SReWAM weights. Prismatic `.pt` checkpoints use a separate loader and model.

```bash
mkdir -p third_party data/weights/vjepa2
git clone https://github.com/facebookresearch/vjepa2.git third_party/vjepa2
git -C third_party/vjepa2 checkout 204698b45b3712590f06245fbfba32d3be539812
export VJEPA_SOURCE_ROOT="$PWD/third_party/vjepa2"
export VJEPA_CHECKPOINT="$PWD/data/weights/vjepa2/vjepa2_1_vitg_384.pt"
wget -O "$VJEPA_CHECKPOINT" https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitg_384.pt
```

## Train the LIBERO WE configuration

Prepare a compatible LeRobot dataset from [physical-intelligence/libero](https://huggingface.co/datasets/physical-intelligence/libero)
or convert a local dataset and keep the episode metadata, Parquet data, and videos where needed.
Follow the [JEPA training guide](README_JEPAWAM.md) to compute normalization statistics,
precompute the paired V-JEPA targets, and train the JEPA-adapted backbone if needed. The online
configuration below computes current features during TTT-only training. It uses the already trained
backbone and normalization assets. Stage the norm stats at `assets/pi05_libero/physical-intelligence/libero/norm_stats.json`
or supply the checkpoint's `assets` directory via `--data.assets.assets-dir`.

```bash
export LIBERO_DATA="$PWD/data/libero_lerobot"
export JEPA_STEP=/path/to/trained/pi05_libero_vjepa_aux/step
export CONFIG_NAME=pi05_libero_ttt_wrapper_explicit_jepa_ttt_only_online

uv run scripts/train.py "$CONFIG_NAME" \
  --exp-name libero-we \
  --data.dataset-root "$LIBERO_DATA" \
  --data.assets.assets-dir "$JEPA_STEP/assets" \
  --data.vjepa-online-checkpoint "$VJEPA_CHECKPOINT" \
  --data.vjepa-online-source-root "$VJEPA_SOURCE_ROOT" \
  --weight-loader.params-path "$JEPA_STEP/params" \
  --no-wandb-enabled
```

The matched LIBERO WE configuration uses 16 observations at stride 8 and TBPTT segments of 8 observations.
The online TTT-only configs freeze the backbone and optimize action flow loss through the TTT path.
Other routes and the `action_expert` training mode use their own saved settings. See the
[config registry](src/openpi/training/config.py), [TTT variants](README_TTT.md), and [online LIBERO notes](README_PSC_TTT.md).
Use `--resume` with the same config and experiment name to resume an existing run.

## One-step inference

Serve the trained SReWAM checkpoint with the config used during training. This example uses the same
LIBERO WE config from the training section. Change `--num-steps 1` to `--num-steps 4` for the paper's
four-step protocol. Omit both teacher flags when serving an implicit route.

```bash
export SREWAM_STEP=/path/to/trained/srewam/step
uv run scripts/serve_policy.py --port 8000 --num-steps 1 \
  --vjepa-checkpoint "$VJEPA_CHECKPOINT" --vjepa-source-root "$VJEPA_SOURCE_ROOT" \
  policy:checkpoint --policy.config "$CONFIG_NAME" --policy.dir "$SREWAM_STEP"
```

Use one active evaluator per stateful policy server. Programmatic callers should reset the policy between
episodes and execute the trained observation stride between inference requests. [WebSocket client notes](docs/remote_inference.md)

## Evaluation

In a separate terminal, use the [LIBERO evaluator setup](README_LIBERO_EVAL.md) to provision the
simulator and assets. The pinned LIBERO-Plus install uses the standard LIBERO requirements and fetches
the LIBERO-Plus source and asset archive. LIBERO-Plus evaluates one episode per perturbation variant.
Use `standard` with the standard evaluator environment to run the 50-episode-per-task protocol.

```bash
mkdir -p third_party
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git third_party/libero
bash scripts/setup_libero_plus.sh install
RUN_ID=libero-we-1step TASK_SUITE=libero_spatial REPLAN_STEPS=8 \
  TASK_START=0 TASK_END=1 bash scripts/run_libero_evaluation.sh plus
```

Remove the range overrides and run the other three suites for the full LIBERO-Plus evaluation. The
[rollout guide](README_LIBERO_EVAL.md) documents suite names, sharding, resuming, and category-macro reports.
Use the [RoboTwin adapter guide](examples/robotwin/README.md) for RoboTwin 2.0 and the
[Piper guide](docs/piper_finetune.md) for the separately trained Piper experiment. Their robot data,
simulation assets, and trained weights are external inputs.

## Tests

```bash
uv run pytest -m 'not manual'
uv run pytest src/openpi/models/ttt_inference_test.py src/openpi/models/ttt_integration_test.py \
  scripts/serve_policy_test.py examples/libero/main_test.py examples/robotwin/adapter_test.py
```

Some general upstream tests download tokenizer or dataset assets. Full training, V-JEPA encoding,
and rollout benchmarks require the relevant external assets and compute. The SReWAM JAX checkpoints
use the JAX implementation. Upstream PyTorch support applies to its compatible baseline π₀/π₀.₅ models.

## Attribution

This implementation builds on [Physical Intelligence OpenPI](https://github.com/Physical-Intelligence/openpi),
[JEPA-WAM](https://spritewithoutice.github.io/JEPA_WAM/), and [Meta FAIR V-JEPA](https://github.com/facebookresearch/vjepa2).
The [Apache 2.0 license](LICENSE) and [Gemma terms](LICENSE_GEMMA.txt) are preserved here.
See the [SReWAM citation](../README.md#citation).
