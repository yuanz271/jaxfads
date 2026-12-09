import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from conftest import device_batch_size, make_model_conf, make_sample_data

from jaxfads.smoother import XFADS
from jaxfads.training import train


def test_train_with_param_schedule_anneals_noise():
    """``train(..., param_schedule=...)`` drives noise on schedule when frozen."""
    batch_size = device_batch_size(4)
    n_trials = 2 * batch_size
    data = make_sample_data(
        n_trials=n_trials, n_steps=6, observation_dim=6, input_dim=1, seed=42
    )
    conf = make_model_conf(observation_dim=6, state_dim=2, input_dim=1)
    model = XFADS(conf, jax.random.key(0)).initialize(*data)
    approx = model.approx

    max_epoch = 2
    total_steps = max_epoch * (n_trials // batch_size)
    decay = optax.exponential_decay(2.0, total_steps - 1, 0.01 / 2.0, end_value=0.01)

    def schedule(m, step):
        return eqx.tree_at(lambda x: x.noise, m, approx.free_from_kw(scale=decay(step)))

    trained = train(
        model,
        data,
        conf={
            "max_epoch": max_epoch,
            "batch_size": batch_size,
            "seed": 0,
            "model_transformations": [],
            "freeze_paths": ["noise"],
        },
        param_schedule=schedule,
    )

    expected_final = approx.free_from_kw(scale=0.01)
    assert jnp.allclose(trained.noise, expected_final, atol=1e-5)


def test_param_schedule_without_freeze_paths_gets_fought_by_optimizer():
    """Without ``freeze_paths``, optimizer updates perturb scheduled ``noise``."""
    batch_size = device_batch_size(4)
    data = make_sample_data(
        n_trials=2 * batch_size, n_steps=6, observation_dim=6, input_dim=1, seed=42
    )
    conf = make_model_conf(observation_dim=6, state_dim=2, input_dim=1)
    model = XFADS(conf, jax.random.key(0)).initialize(*data)
    approx = model.approx

    def schedule(m, step):
        del step
        return eqx.tree_at(lambda x: x.noise, m, approx.free_from_kw(scale=1.0))

    trained = train(
        model,
        data,
        conf={
            "max_epoch": 2,
            "batch_size": batch_size,
            "seed": 0,
            "model_transformations": [],
            "freeze_paths": [],
        },
        param_schedule=schedule,
    )
    expected = approx.free_from_kw(scale=1.0)
    assert not jnp.allclose(trained.noise, expected, atol=1e-5)
