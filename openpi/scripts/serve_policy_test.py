"""Tests for inference step selection without loading a checkpoint."""

from unittest import mock

import pytest

from scripts import serve_policy


@mock.patch("scripts.serve_policy._policy_config.create_trained_policy")
@mock.patch("scripts.serve_policy._config.get_config")
def test_checkpoint_step_choices(get_config, create_trained_policy):
    checkpoint = serve_policy.Checkpoint(config="pi05_piper_jepa_ttt_joint", dir="/checkpoint")
    for steps in (1, 4, 10):
        serve_policy.create_policy(serve_policy.Args(policy=checkpoint, num_steps=steps))
        assert create_trained_policy.call_args.kwargs["sample_kwargs"] == {"num_steps": steps}
    assert get_config.call_count == 3


@mock.patch("scripts.serve_policy._policy_config.create_trained_policy")
@mock.patch("scripts.serve_policy._config.get_config")
def test_default_policy_and_invalid_step_count(get_config, create_trained_policy):
    serve_policy.create_policy(serve_policy.Args(env=serve_policy.EnvMode.LIBERO, num_steps=4))
    assert create_trained_policy.call_args.kwargs["sample_kwargs"] == {"num_steps": 4}
    with pytest.raises(ValueError, match="num_steps must be positive"):
        serve_policy.create_policy(serve_policy.Args(num_steps=0))
    assert get_config.call_count == 1


@mock.patch("scripts.serve_policy._policy_config.create_trained_policy")
def test_joint_checkpoint_ablation_switches_modules(create_trained_policy):
    checkpoint = serve_policy.Checkpoint(config="pi05_piper_jepa_ttt_joint", dir="/checkpoint")
    expected = {
        serve_policy.PiperAblation.PI05: (False, False),
        serve_policy.PiperAblation.PI05_JEPA: (True, False),
        serve_policy.PiperAblation.PI05_JEPA_TTT: (True, True),
    }
    for ablation, (use_jepa, use_ttt) in expected.items():
        args = serve_policy.Args(policy=checkpoint, ablation=ablation, num_steps=4)
        if use_ttt:
            args.vjepa_checkpoint = "/vjepa.pt"
            args.vjepa_source_root = "/vjepa2"
        serve_policy.create_policy(args)
        config = create_trained_policy.call_args.args[0]
        assert config.name == "pi05_piper_jepa_ttt_joint"
        assert config.model.use_vjepa_aux is use_jepa
        assert config.model.ttt_enabled is use_ttt
        assert config.model.vjepa_aux_loss_enabled is False
        assert config.model.ttt_update_first_denoise_only is True
        assert create_trained_policy.call_args.kwargs["sample_kwargs"] == {"num_steps": 4}
        assert ("online_vjepa_checkpoint" in create_trained_policy.call_args.kwargs) is use_ttt


def test_ttt_ablation_requires_online_encoder_paths():
    checkpoint = serve_policy.Checkpoint(config="pi05_piper_jepa_ttt_joint", dir="/checkpoint")
    args = serve_policy.Args(policy=checkpoint, ablation=serve_policy.PiperAblation.PI05_JEPA_TTT)
    with pytest.raises(ValueError, match="vjepa-checkpoint"):
        serve_policy.create_policy(args)
