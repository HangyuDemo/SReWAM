"""Capture a failed JAX training batch and replay its forward loss.

This module is imported only after a non-finite training step. It never changes
the optimizer or a successful training step.
"""

import json
import logging
import os
from pathlib import Path

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def _save_local_batch(directory: Path, batch: tuple) -> None:
    """Save each process's addressable shards without gathering a global batch."""
    rank = jax.process_index()
    arrays = {}
    leaves = []
    for leaf_index, (keypath, leaf) in enumerate(jax.tree_util.tree_flatten_with_path(batch)[0]):
        if not isinstance(leaf, jax.Array):
            raise TypeError(f"Unexpected batch leaf at {jax.tree_util.keystr(keypath)}: {type(leaf)}")
        record = {
            "path": jax.tree_util.keystr(keypath),
            "global_shape": list(leaf.shape),
            "dtype": str(leaf.dtype),
            "shards": [],
        }
        for shard_index, shard in enumerate(leaf.addressable_shards):
            name = f"leaf_{leaf_index}_shard_{shard_index}"
            value = np.asarray(jax.device_get(shard.data))
            arrays[name] = value
            finite = np.isfinite(value)
            record["shards"].append({
                "array": name,
                "global_index": [str(index) for index in shard.index],
                "shape": list(value.shape),
                "nonfinite_count": int(value.size - np.count_nonzero(finite)),
                "finite_max_abs": float(np.max(np.abs(value[finite]))) if np.any(finite) else None,
            })
        leaves.append(record)
    temporary = directory / f"batch_rank_{rank}.npz.tmp"
    with temporary.open("wb") as stream:
        np.savez(stream, **arrays)
    os.replace(temporary, directory / f"batch_rank_{rank}.npz")
    _write_json(directory / f"batch_rank_{rank}.json", {"rank": rank, "leaves": leaves})


def _finite_max_abs(value: jax.Array, axes: tuple[int, ...]) -> jax.Array:
    return jnp.max(jnp.where(jnp.isfinite(value), jnp.abs(value), 0), axis=axes)


def _replay_forward(config, rng, state, batch):
    model = nnx.merge(state.model_def, state.params)
    model.train()
    observation, actions = batch
    if not config.model.ttt_enabled or actions.ndim != 4:
        raise ValueError("Temporal TTT diagnostics require [batch, time, horizon, dim] actions")
    time_steps = actions.shape[1]
    observations_time = jax.tree.map(
        lambda value: None if value is None else jnp.swapaxes(value, 0, 1), observation,
    )
    actions_time = jnp.swapaxes(actions, 0, 1)
    keys = jax.random.split(jax.random.fold_in(rng, state.step), time_steps)

    def frame(carry, inputs):
        frame_observation, frame_actions, frame_rng = inputs
        flow, _, next_state = model._ttt_loss_frame(  # noqa: SLF001
            frame_rng, frame_observation, frame_actions, carry, train=True,
        )
        components = (next_state.w1, next_state.b1, next_state.w2, next_state.b2)
        nonfinite = sum(
            jnp.sum(~jnp.isfinite(value), axis=tuple(range(2, value.ndim)))
            for value in components
        )
        finite_max_abs = jnp.max(jnp.stack([
            _finite_max_abs(value, tuple(range(2, value.ndim))) for value in components
        ]), axis=0)
        return next_state, (flow, nonfinite, finite_max_abs)

    _, (flow_time, memory_nonfinite_time, memory_max_abs_time) = jax.lax.scan(
        frame,
        model.empty_ttt_state(actions.shape[0]),
        (observations_time, actions_time, keys),
    )
    flow = jnp.swapaxes(flow_time, 0, 1)
    trainable = state.params.filter(config.trainable_filter)
    param_nonfinite = sum(jnp.sum(~jnp.isfinite(value)) for value in jax.tree.leaves(trainable))
    result = {
        "flow_nonfinite_count": jnp.sum(~jnp.isfinite(flow), axis=-1),
        "flow_mean": jnp.mean(flow, axis=-1),
        "flow_finite_max_abs": _finite_max_abs(flow, (-1,)),
        "action_finite_max_abs": _finite_max_abs(actions, (-2, -1)),
        "state_finite_max_abs": _finite_max_abs(observation.state, (-1,)),
        "memory_nonfinite_count": jnp.transpose(memory_nonfinite_time, (2, 0, 1)),
        "memory_finite_max_abs": jnp.transpose(memory_max_abs_time, (2, 0, 1)),
        "trainable_param_nonfinite_count": param_nonfinite,
    }
    if observation.time_valid_mask is not None:
        mask = observation.time_valid_mask.astype(jnp.float32)
        result["time_valid_mask"] = observation.time_valid_mask
        result["replay_loss"] = jnp.sum(flow * mask[..., None]) / (
            jnp.maximum(mask.sum(), 1) * flow.shape[-1]
        )
    else:
        result["replay_loss"] = jnp.mean(flow)
    if observation.vjepa_current is not None:
        result["vjepa_current_finite_max_abs"] = _finite_max_abs(observation.vjepa_current, (-2, -1))
    return result


def capture(config, rng, state, batch, step: int, state_sharding, data_sharding, replicated_sharding):
    """Write the exact failing batch, then identify failing samples/time positions."""
    directory = Path(str(config.checkpoint_dir)) / "nonfinite_diagnostics" / f"step_{step:06d}"
    directory.mkdir(parents=True, exist_ok=True)
    try:
        _save_local_batch(directory, batch)
    except Exception:
        logging.exception("Could not save non-finite batch on rank %d", jax.process_index())

    replay = jax.jit(
        lambda key, train_state, inputs: _replay_forward(config, key, train_state, inputs),
        in_shardings=(replicated_sharding, state_sharding, data_sharding),
        out_shardings=replicated_sharding,
    )
    metrics = jax.device_get(replay(rng, state, batch))
    if jax.process_index() == 0:
        temporary = directory / "forward_replay.npz.tmp"
        with temporary.open("wb") as stream:
            np.savez(stream, **metrics)
        os.replace(temporary, directory / "forward_replay.npz")
        bad = np.argwhere(np.asarray(metrics["flow_nonfinite_count"]) > 0)
        bad_memory = np.argwhere(np.asarray(metrics["memory_nonfinite_count"]) > 0)
        summary = {
            "optimizer_step": step,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "flow_shape": list(metrics["flow_nonfinite_count"].shape),
            "bad_sample_time_positions": bad.tolist(),
            "bad_memory_sample_time_layer_positions": bad_memory.tolist(),
            "trainable_param_nonfinite_count": int(metrics["trainable_param_nonfinite_count"]),
            "replay_loss": str(metrics["replay_loss"]),
            "batch_files": f"batch_rank_*.npz and batch_rank_*.json",
            "replay_file": "forward_replay.npz",
        }
        _write_json(directory / "summary.json", summary)
        logging.error("Non-finite diagnostic saved to %s: %s", directory, summary)
