import dataclasses
import enum
import logging
import pathlib
import socket

import tyro

from openpi.policies import policy as _policy
from openpi.policies import policy_config as _policy_config
from openpi.serving import websocket_policy_server
from openpi.training import config as _config


class EnvMode(enum.Enum):
    """Supported environments."""

    ALOHA = "aloha"
    ALOHA_SIM = "aloha_sim"
    DROID = "droid"
    LIBERO = "libero"


class PiperAblation(enum.Enum):
    """Inference variants of one jointly trained Piper checkpoint."""

    PI05 = "pi05"
    PI05_JEPA = "pi05_jepa"
    PI05_JEPA_TTT = "pi05_jepa_ttt"


@dataclasses.dataclass
class Checkpoint:
    """Load a policy from a trained checkpoint."""

    # Training config name (e.g., "pi0_aloha_sim").
    config: str
    # Checkpoint directory (e.g., "checkpoints/pi0_aloha_sim/exp/10000").
    dir: str


@dataclasses.dataclass
class Default:
    """Use the default policy for the given environment."""


@dataclasses.dataclass
class Args:
    """Arguments for the serve_policy script."""

    # Environment to serve the policy for. This is only used when serving default policies.
    env: EnvMode = EnvMode.ALOHA_SIM

    # If provided, will be used in case the "prompt" key is not present in the data, or if the model doesn't have a default
    # prompt.
    default_prompt: str | None = None

    # Port to serve the policy on.
    port: int = 8000
    # Flow-matching Euler steps at inference; 10 preserves the existing default.
    num_steps: int = 10
    # Switch modules of the same pi05_piper_jepa_ttt_joint checkpoint at inference.
    ablation: PiperAblation | None = None
    # Frozen current-frame V-JEPA encoder, required for the TTT ablation.
    vjepa_checkpoint: pathlib.Path | None = None
    vjepa_source_root: pathlib.Path | None = None
    # Split the JAX prefix and action expert so their latency can be measured separately.
    profile_latency: bool = False
    # Write one JSON record per action chunk, outside the measured inference interval.
    latency_log: pathlib.Path | None = None
    # Record the policy's behavior for debugging.
    record: bool = False

    # Specifies how to load the policy. If not provided, the default policy for the environment will be used.
    policy: Checkpoint | Default = dataclasses.field(default_factory=Default)


# Default checkpoints that should be used for each environment.
DEFAULT_CHECKPOINT: dict[EnvMode, Checkpoint] = {
    EnvMode.ALOHA: Checkpoint(
        config="pi05_aloha",
        dir="gs://openpi-assets/checkpoints/pi05_base",
    ),
    EnvMode.ALOHA_SIM: Checkpoint(
        config="pi0_aloha_sim",
        dir="gs://openpi-assets/checkpoints/pi0_aloha_sim",
    ),
    EnvMode.DROID: Checkpoint(
        config="pi05_droid",
        dir="gs://openpi-assets/checkpoints/pi05_droid",
    ),
    EnvMode.LIBERO: Checkpoint(
        config="pi05_libero",
        dir="gs://openpi-assets/checkpoints/pi05_libero",
    ),
}


def create_default_policy(
    env: EnvMode, *, default_prompt: str | None = None, num_steps: int = 10, profile_latency: bool = False
) -> _policy.Policy:
    """Create a default policy for the given environment."""
    if checkpoint := DEFAULT_CHECKPOINT.get(env):
        return _policy_config.create_trained_policy(
            _config.get_config(checkpoint.config),
            checkpoint.dir,
            default_prompt=default_prompt,
            sample_kwargs={"num_steps": num_steps},
            profile_latency=profile_latency,
        )
    raise ValueError(f"Unsupported environment mode: {env}")


def create_policy(args: Args) -> _policy.Policy:
    """Create a policy from the given arguments."""
    if args.num_steps < 1:
        raise ValueError(f"num_steps must be positive, got {args.num_steps}")
    match args.policy:
        case Checkpoint():
            train_config = _config.get_config(args.policy.config)
            online_vjepa = {}
            if (args.vjepa_checkpoint is None) != (args.vjepa_source_root is None):
                raise ValueError("Pass both --vjepa-checkpoint and --vjepa-source-root")
            if args.ablation is not None:
                if args.policy.config != "pi05_piper_jepa_ttt_joint":
                    raise ValueError("Piper ablations require the pi05_piper_jepa_ttt_joint checkpoint config")
                model = train_config.model
                model = dataclasses.replace(
                    model,
                    use_vjepa_aux=args.ablation is not PiperAblation.PI05,
                    vjepa_aux_loss_enabled=False,
                    ttt_enabled=args.ablation is PiperAblation.PI05_JEPA_TTT,
                    ttt_update_first_denoise_only=True,
                )
                train_config = dataclasses.replace(train_config, model=model)
                if args.ablation is PiperAblation.PI05_JEPA_TTT:
                    if args.vjepa_checkpoint is None or args.vjepa_source_root is None:
                        raise ValueError("The TTT ablation requires --vjepa-checkpoint and --vjepa-source-root")
                    online_vjepa = {
                        "online_vjepa_checkpoint": str(args.vjepa_checkpoint),
                        "online_vjepa_source_root": str(args.vjepa_source_root),
                    }
            elif args.vjepa_checkpoint is not None:
                model = train_config.model
                if not model.ttt_enabled or model.ttt_memory_source != "explicit_jepa":
                    raise ValueError("Online V-JEPA serving is only supported for explicit-JEPA TTT checkpoints")
                online_vjepa = {
                    "online_vjepa_checkpoint": str(args.vjepa_checkpoint),
                    "online_vjepa_source_root": str(args.vjepa_source_root),
                }
            return _policy_config.create_trained_policy(
                train_config,
                args.policy.dir,
                default_prompt=args.default_prompt,
                sample_kwargs={"num_steps": args.num_steps},
                profile_latency=args.profile_latency,
                **online_vjepa,
            )
        case Default():
            if args.ablation is not None:
                raise ValueError("Piper ablations require policy:checkpoint")
            return create_default_policy(
                args.env, default_prompt=args.default_prompt, num_steps=args.num_steps,
                profile_latency=args.profile_latency,
            )


def main(args: Args) -> None:
    if args.latency_log is not None and not args.profile_latency:
        raise ValueError("--latency-log requires --profile-latency")
    policy = create_policy(args)
    policy_metadata = {
        **policy.metadata,
        "num_inference_steps": args.num_steps,
        "ablation": args.ablation.value if args.ablation is not None else None,
        "latency_profile_enabled": args.profile_latency,
    }
    logging.info("Flow-matching inference steps: %d", args.num_steps)

    # Record the policy's behavior.
    if args.record:
        policy = _policy.PolicyRecorder(policy, "policy_records")

    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info("Creating server (host: %s, ip: %s)", hostname, local_ip)

    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=args.port,
        metadata=policy_metadata,
        latency_log=args.latency_log,
    )
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
