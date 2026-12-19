import dataclasses

from flax import nnx
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np

from openpi.models import pi0_config
from openpi.policies import policy as policy_module


def _dummy_config(**kwargs) -> pi0_config.Pi0Config:
    return pi0_config.Pi0Config(
        pi05=True,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        action_horizon=2,
        **kwargs,
    )


def test_disabled_model_has_no_vjepa_parameters():
    model = _dummy_config().create(jax.random.key(0))
    params = flax.traverse_util.flatten_dict(nnx.state(model).to_pure_dict(), sep="/")
    assert not any("vjepa_" in path for path in params)


def test_vjepa_aux_forward_and_inference_prefix():
    config = _dummy_config(
        use_vjepa_aux=True,
        vjepa_num_queries=4,
        vjepa_query_grid_size=2,
        vjepa_target_grid_size=3,
        vjepa_target_dim=16,
    )
    model = config.create(jax.random.key(0))
    observation, actions = config.fake_obs(1), config.fake_act(1)

    flow_loss, aux_loss = model.compute_loss_components(jax.random.key(1), observation, actions)
    assert flow_loss.shape == (1, config.action_horizon)
    assert aux_loss is not None
    assert aux_loss.shape == (1,)
    assert jnp.all(jnp.isfinite(flow_loss))
    assert jnp.all(jnp.isfinite(aux_loss))

    inference_observation = dataclasses.replace(observation, vjepa_target=None)
    _, prefix_mask, prefix_ar_mask = model.embed_prefix(inference_observation)
    assert jnp.all(prefix_mask[:, -config.vjepa_num_queries :])
    assert prefix_ar_mask[-config.vjepa_num_queries :].tolist() == [True, False, False, False]


def test_masked_queries_do_not_change_flow_prediction():
    base_config = _dummy_config()
    aux_config = _dummy_config(
        use_vjepa_aux=True,
        vjepa_num_queries=4,
        vjepa_query_grid_size=2,
        vjepa_target_grid_size=3,
        vjepa_target_dim=16,
        vjepa_action_attends_queries=False,
    )
    base_model = base_config.create(jax.random.key(0))
    aux_model = aux_config.create(jax.random.key(0))
    base_observation, actions = base_config.fake_obs(1), base_config.fake_act(1)
    aux_observation = dataclasses.replace(
        base_observation,
        vjepa_target=jnp.ones((1, 9, 16), dtype=jnp.float16),
    )

    base_flow, _ = base_model.compute_loss_components(jax.random.key(1), base_observation, actions)
    aux_flow, _ = aux_model.compute_loss_components(jax.random.key(1), aux_observation, actions)
    assert jnp.allclose(base_flow, aux_flow, atol=2e-3, rtol=2e-3)


def test_split_action_prefix_matches_regular_inference():
    config = _dummy_config(
        use_vjepa_aux=True,
        vjepa_num_queries=4,
        vjepa_query_grid_size=2,
        vjepa_target_grid_size=3,
        vjepa_target_dim=16,
    )
    model = config.create(jax.random.key(0))
    observation = dataclasses.replace(config.fake_obs(1), vjepa_target=None)
    rng = jax.random.key(1)
    noise = jnp.zeros((1, config.action_horizon, config.action_dim))

    regular = model.sample_actions(rng, observation, num_steps=1, noise=noise)
    prepared = model.prepare_action_prefix(observation)
    split = model.sample_actions(rng, observation, num_steps=1, noise=noise, prepared_prefix=prepared)

    np.testing.assert_allclose(np.asarray(split), np.asarray(regular), rtol=1e-5, atol=1e-5)


def test_profiled_policy_reports_synchronized_latencies():
    config = _dummy_config()
    model = config.create(jax.random.key(0))
    policy = policy_module.Policy(model, profile_latency=True, sample_kwargs={"num_steps": 1})
    observation = jax.tree.map(lambda x: np.asarray(x[0]) if x is not None else None, config.fake_obs(1).to_dict())

    output = policy.infer(observation, seed=1)

    assert output["actions"].shape == (config.action_horizon, config.action_dim)
    timing = output["policy_timing"]
    assert 0 < timing["action_expert_ms"] <= timing["e2e_ms"]


def test_profiled_ttt_policy_commits_memory_before_e2e_stop():
    config = _dummy_config(
        use_vjepa_aux=True,
        vjepa_num_queries=4,
        vjepa_query_grid_size=2,
        vjepa_target_grid_size=3,
        vjepa_target_dim=16,
        vjepa_aux_loss_enabled=False,
        ttt_enabled=True,
        ttt_num_register_tokens=2,
        ttt_num_future_tokens=1,
    )
    model = config.create(jax.random.key(0))
    policy = policy_module.Policy(model, profile_latency=True, sample_kwargs={"num_steps": 1})
    observation = jax.tree.map(lambda x: np.asarray(x[0]) if x is not None else None, config.fake_obs(1).to_dict())

    output = policy.infer(observation, seed=1)

    assert output["actions"].shape == (config.action_horizon, config.action_dim)
    assert 0 < output["policy_timing"]["action_expert_ms"] <= output["policy_timing"]["e2e_ms"]
    np.testing.assert_array_equal(np.asarray(policy._ttt_state.step), [[1]])  # noqa: SLF001
