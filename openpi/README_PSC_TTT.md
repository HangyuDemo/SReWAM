# Online LIBERO TTT-only training

The four online LIBERO configurations end in `_ttt_only_online`. They initialize from a trained
π₀.₅ + JEPA checkpoint and freeze the perception and policy backbone. The only objective in this
stage is action flow loss. Explicit variants encode the current frame during training. Implicit
variants write memory from the policy suffix. Neither online variant reads a precomputed target directory.

From `SReWAM/openpi`, follow the [installation and training example](README.md#train-the-libero-we-configuration)
and stage the LIBERO LeRobot dataset, normalization stats, and JEPA checkpoint beside the policy project.
For explicit runs, stage the V-JEPA source and ViT-g weights as well. `VJEPA_SOURCE_ROOT` and
`VJEPA_CHECKPOINT` in the example point to these assets. The Tyro flags `--data.vjepa-online-source-root`
and `--data.vjepa-online-checkpoint` override the config defaults.

The config prefix is `pi05_libero_ttt_`. Choose `wrapper_explicit_jepa`, `wrapper_implicit_full`,
`inline_explicit_jepa`, or `inline_implicit_full` before the `_ttt_only_online` suffix. Continue an
existing run with its original config, experiment name, and `--resume`. For cluster jobs, run the same
training entry point from the nested directory inside an allocation with the required GPUs. The
historical PSC submission scripts are absent from this source snapshot.

The online configs save resume checkpoints every 200 steps and evaluate held-out action loss every
400 steps using a seeded episode split. The best checkpoint is selected by held-out flow loss. For
deployment, load the matching config and a completed step directory. The [policy server example](README.md#one-step-inference)
encodes current features for an explicit checkpoint.
