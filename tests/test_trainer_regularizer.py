import jax
import jax.numpy as jnp
from conftest import device_batch_size, make_model_conf, make_sample_data

from jaxfads.smoother import XFADS
from jaxfads.training import train


def test_train_applies_regularizer():
    """A regularizer passed to ``train`` is wired into the optimized loss."""
    batch_size = device_batch_size(4)
    data = make_sample_data(
        n_trials=2 * batch_size, n_steps=6, observation_dim=6, input_dim=1, seed=42
    )
    conf = make_model_conf(observation_dim=6, state_dim=2, input_dim=1)
    train_conf = {
        "max_epoch": 2,
        "batch_size": batch_size,
        "seed": 0,
        "model_transformations": [],
    }

    def strong_reg(m):
        return 1e2 * jnp.sum(m.noise**2)

    def fresh_model():
        return XFADS(conf, jax.random.key(0)).initialize(*data)

    base = train(fresh_model(), data, conf=train_conf)
    reg = train(fresh_model(), data, conf=train_conf, regularizer=strong_reg)

    assert jnp.any(base.noise != reg.noise)
