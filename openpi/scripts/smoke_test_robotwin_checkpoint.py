#!/usr/bin/env python3
"""Run repeated one-step Pi0.5 + explicit-JEPA inference on real RoboTwin frames."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import statistics
import time

import jax
import numpy as np

from openpi.policies import policy_config
from openpi.training import config


def _numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _rgb_hwc_uint8(value) -> np.ndarray:
    image = _numpy(value)
    if image.ndim != 3:
        raise ValueError(f"Expected an RGB image, got shape {image.shape}")
    if image.shape[0] == 3 and image.shape[-1] != 3:
        image = np.moveaxis(image, 0, -1)
    if image.shape[-1] != 3:
        raise ValueError(f"Expected three RGB channels, got shape {image.shape}")
    if image.dtype != np.uint8:
        if not np.issubdtype(image.dtype, np.floating):
            raise ValueError(f"Unsupported image dtype {image.dtype}")
        if image.size and float(np.nanmax(image)) <= 1.0:
            image = image * 255.0
        image = np.clip(image, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(image)


def _scalar_int(value) -> int:
    if hasattr(value, "item"):
        value = value.item()
    return int(value)


def _prompt(sample) -> str:
    task = sample.get("task")
    if isinstance(task, str) and task:
        return task
    if isinstance(task, (list, tuple)) and task:
        return str(task[0])
    return "Pick up the bottle and place it upright."


def _observation(sample) -> dict:
    images = {
        "cam_high": _rgb_hwc_uint8(sample["observation.images.cam_high"]),
        "cam_left_wrist": _rgb_hwc_uint8(sample["observation.images.cam_left_wrist"]),
        "cam_right_wrist": _rgb_hwc_uint8(sample["observation.images.cam_right_wrist"]),
    }
    state = _numpy(sample["observation.state"]).astype(np.float32, copy=False).reshape(-1)
    if state.shape != (14,) or not np.isfinite(state).all():
        raise ValueError(f"Expected finite 14D state, got shape {state.shape}")
    return {
        "state": state,
        "images": images,
        "prompt": _prompt(sample),
        "vjepa_online_image": images["cam_high"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--vjepa-checkpoint", type=Path, required=True)
    parser.add_argument("--vjepa-source-root", type=Path, required=True)
    parser.add_argument("--duration-seconds", type=int, default=1200)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.duration_seconds <= 0:
        parser.error("--duration-seconds must be positive")
    for path in (args.checkpoint_dir / "params", args.checkpoint_dir / "assets", args.dataset_root / "meta/info.json", args.vjepa_checkpoint, args.vjepa_source_root):
        if not path.exists():
            raise FileNotFoundError(path)

    devices = jax.devices()
    if not any(device.platform == "gpu" for device in devices):
        raise RuntimeError(f"Expected a GPU allocation; JAX sees {devices}")
    logging.info("JAX devices: %s", devices)

    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset(repo_id="robotwin2_clean20_v21", root=str(args.dataset_root))
    if len(dataset) == 0:
        raise RuntimeError("The Clean20 LeRobot dataset is empty")
    logging.info("Loaded dataset with %d frames", len(dataset))

    train_config = config.get_config("pi05_robotwin2_clean20_ttt_wrapper_explicit_jepa_ttt_only")
    policy = policy_config.create_trained_policy(
        train_config,
        args.checkpoint_dir,
        sample_kwargs={"num_steps": 1},
        online_vjepa_checkpoint=str(args.vjepa_checkpoint),
        online_vjepa_source_root=str(args.vjepa_source_root),
    )
    if not policy.metadata.get("online_vjepa_enabled"):
        raise RuntimeError("The policy did not initialize its online V-JEPA encoder")
    if policy.metadata.get("ttt_observation_stride") != 8:
        raise RuntimeError(f"Unexpected TTT observation stride: {policy.metadata}")
    logging.info("Loaded policy metadata: %s", policy.metadata)

    # One successful warm-up proves that checkpoint loading, V-JEPA encoding,
    # policy transforms, and one denoising step all work before the 20-minute run.
    frame_index = 0
    sample = dataset[frame_index]
    observation = _observation(sample)
    current_episode = _scalar_int(sample["episode_index"])
    policy.reset()
    warmup_start = time.monotonic()
    first_result = policy.infer(observation, seed=args.seed)
    first_actions = np.asarray(first_result["actions"], dtype=np.float32)
    if first_actions.shape != (50, 14) or not np.isfinite(first_actions).all():
        raise RuntimeError(f"Warm-up returned invalid actions: {first_actions.shape}")
    logging.info(
        "Warm-up passed: one denoising step, actions=%s, wall=%.2fs, policy=%.1fms",
        first_actions.shape,
        time.monotonic() - warmup_start,
        first_result["policy_timing"]["infer_ms"],
    )

    start = time.monotonic()
    deadline = start + args.duration_seconds
    inference_count = 1
    reset_count = 0
    latencies = [time.monotonic() - warmup_start]
    last_report = start
    frame_index += 8  # Match the trained one-observation-per-eight-frames cadence.

    try:
        while time.monotonic() < deadline:
            frame_index %= len(dataset)
            sample = dataset[frame_index]
            episode = _scalar_int(sample["episode_index"])
            if episode != current_episode:
                policy.reset()
                current_episode = episode
                reset_count += 1
            observation = _observation(sample)
            call_start = time.monotonic()
            result = policy.infer(observation, seed=(args.seed + inference_count) % (2**32))
            latency = time.monotonic() - call_start
            actions = np.asarray(result["actions"], dtype=np.float32)
            if actions.shape != (50, 14) or not np.isfinite(actions).all():
                raise RuntimeError(
                    f"Invalid actions at inference {inference_count}: shape={actions.shape}, "
                    f"finite={bool(np.isfinite(actions).all())}"
                )
            inference_count += 1
            latencies.append(latency)
            frame_index += 8
            now = time.monotonic()
            if now - last_report >= 60:
                logging.info(
                    "Progress: elapsed=%.1f/%.1fs calls=%d mean_wall=%.2fs last_policy=%.1fms",
                    now - start,
                    args.duration_seconds,
                    inference_count,
                    statistics.fmean(latencies),
                    result["policy_timing"]["infer_ms"],
                )
                last_report = now
    finally:
        elapsed = time.monotonic() - start
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        summary = {
            "checkpoint_dir": str(args.checkpoint_dir.resolve()),
            "duration_seconds_requested": args.duration_seconds,
            "duration_seconds_elapsed": elapsed,
            "denoising_steps_per_inference": 1,
            "action_shape": [50, 14],
            "inferences_including_warmup": inference_count,
            "episode_resets": reset_count,
            "mean_wall_seconds": statistics.fmean(latencies),
            "max_wall_seconds": max(latencies),
            "status": "passed" if elapsed >= args.duration_seconds and inference_count > 1 else "incomplete",
        }
        args.output_json.write_text(json.dumps(summary, indent=2) + "\n")
        logging.info("Smoke summary saved: %s", args.output_json)
        logging.info("Summary: %s", summary)


if __name__ == "__main__":
    main()
