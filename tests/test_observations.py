import chex
import pytest
from conftest import MockDynamics  # noqa: F401 - class registration side-effect
from jax import numpy as jnp
from jax import random as jrnd
from omegaconf import OmegaConf

from jaxfads import XFADS
from jaxfads.base import Observation
from jaxfads.constraints import _EPS
from jaxfads.distributions import MVN
from jaxfads.observations import GLM, Gaussian, quadratic_diag


def _poisson_conf(latent_dim: int, observation_dim: int, *, n_steps: int = 0):
    return OmegaConf.create({
        "model": "GLM",
        "latent_dim": latent_dim,
        "observation_dim": observation_dim,
        "n_steps": n_steps,
        "norm_readout": False,
        "likelihood": "Poisson",
        "_approx_name": "MVN",
        # Default readout initializer is "fa".
    })


def _gaussian_conf(latent_dim: int, observation_dim: int, *, n_steps: int = 0):
    return OmegaConf.create({
        "model": "GLM",
        "latent_dim": latent_dim,
        "observation_dim": observation_dim,
        "cov": [1.0] * observation_dim,
        "n_steps": n_steps,
        "norm_readout": False,
        "likelihood": "Gaussian",
        "_approx_name": "MVN",
        # Default readout initializer is "fa".
    })


def test_poisson_eloglik_shape_and_finite():
    key = jrnd.key(0)
    state_dim = 2
    observation_dim = 3

    conf = _poisson_conf(state_dim, observation_dim)
    observation = GLM(conf, key)

    approx = MVN(dim=state_dim, rank=state_dim)
    mp = approx.pack(jnp.zeros(state_dim), jnp.eye(state_dim))
    y = jnp.ones((observation_dim,))

    ll = observation.eloglik(key, jnp.array(0), mp, y, approx, mc_size=1)
    chex.assert_shape(ll, ())
    chex.assert_tree_all_finite(ll)


def test_gaussian_eloglik_shape_and_finite():
    key = jrnd.key(1)
    state_dim = 2
    observation_dim = 3

    conf = _gaussian_conf(state_dim, observation_dim)
    observation = GLM(conf, key)

    approx = MVN(dim=state_dim, rank=state_dim)
    mp = approx.pack(jnp.zeros(state_dim), jnp.eye(state_dim))
    y = jnp.zeros((observation_dim,))

    ll = observation.eloglik(key, jnp.array(0), mp, y, approx, mc_size=1)
    chex.assert_shape(ll, ())
    chex.assert_tree_all_finite(ll)


def test_fa_default_initialize_sets_weight_and_bias():
    key = jrnd.key(2)
    state_dim = 2
    observation_dim = 6

    conf = _poisson_conf(state_dim, observation_dim)
    observation = GLM(conf, key)

    batch, time_steps = 8, 5
    t = jnp.arange(time_steps)
    y = jrnd.poisson(key, jnp.ones((batch, time_steps, observation_dim)))
    u = jnp.zeros((batch, time_steps, 0))
    c = jnp.zeros((batch, time_steps, 0))

    initialized = observation.initialize(t, y, u, c)

    # Readout dimensions should match (obs_dim, state_dim)
    chex.assert_shape(initialized.readout.weight, (observation_dim, state_dim))
    chex.assert_shape(initialized.readout.layer.bias, (observation_dim,))

    chex.assert_tree_all_finite(initialized.readout.weight)
    chex.assert_tree_all_finite(initialized.readout.layer.bias)


@pytest.mark.parametrize("n_steps", [0, 5])
def test_poisson_fa_initialize_scales_weight_to_lograte_space(n_steps):
    """Poisson GLM.initialize maps count-space FA weight into log-rate space."""
    key = jrnd.key(11)
    latent_dim, obs_dim, batch, time_steps = 2, 4, 24, 5
    z = jrnd.normal(key, (batch, time_steps, latent_dim))
    c_true = 0.4 * jrnd.normal(jrnd.key(12), (obs_dim, latent_dim))
    rate = 5.0 * jnp.exp(z @ c_true.T)
    y = jrnd.poisson(jrnd.key(13), rate).astype(jnp.result_type(1.0))
    # Force one dead/zero feature to test the sparse-rate floor stays finite.
    y = y.at[:, :, -1].set(0.0)

    t = jnp.arange(time_steps)
    u = jnp.zeros((batch, time_steps, 0))
    c = jnp.zeros((batch, time_steps, 0))

    poisson_obs = GLM(_poisson_conf(latent_dim, obs_dim, n_steps=n_steps), jrnd.key(0))
    poisson_init = poisson_obs.initialize(t, y, u, c)

    g_conf = _gaussian_conf(latent_dim, obs_dim, n_steps=n_steps)
    g_conf.cov = [0.0] * obs_dim
    count_init = GLM(g_conf, jrnd.key(0)).initialize(t, y, u, c)

    mean_rate = jnp.mean(y, axis=(0, 1))
    expected_w = count_init.readout.weight / jnp.maximum(mean_rate, _EPS)[:, None]
    chex.assert_trees_all_close(poisson_init.readout.weight, expected_w)
    chex.assert_tree_all_finite(poisson_init.readout.weight)
    bias_arr = (
        poisson_init.readout.layer.bias if n_steps == 0 else poisson_init.readout.biases
    )
    chex.assert_tree_all_finite(bias_arr)
    assert float(jnp.linalg.norm(poisson_init.readout.weight)) < float(
        jnp.linalg.norm(count_init.readout.weight)
    )
    chex.assert_trees_all_close(
        Gaussian.link_weight(count_init.readout.weight, mean_rate),
        count_init.readout.weight,
    )


def test_unknown_readout_init_raises():
    key = jrnd.key(3)
    state_dim = 2
    observation_dim = 4

    conf = _poisson_conf(state_dim, observation_dim)
    conf.readout_init = "does_not_exist"
    observation = GLM(conf, key)

    batch, time_steps = 2, 3
    t = jnp.arange(time_steps)
    y = jnp.ones((batch, time_steps, observation_dim))
    u = jnp.zeros((batch, time_steps, 0))
    c = jnp.zeros((batch, time_steps, 0))

    with pytest.raises(ValueError, match="Unknown readout_init"):
        _ = observation.initialize(t, y, u, c)


def test_set_readout_stationary_smoke():
    key = jrnd.key(4)
    state_dim = 2
    observation_dim = 3

    conf = _poisson_conf(state_dim, observation_dim)
    observation = GLM(conf, key)

    weight = jnp.zeros((observation_dim, state_dim))
    bias = jnp.ones((observation_dim,))

    updated = observation.set_readout(weight=weight, bias=bias)
    chex.assert_trees_all_close(updated.readout.weight, weight)
    chex.assert_trees_all_close(updated.readout.layer.bias, bias)


def test_quadratic_diag_matches_dense_diag():
    key = jrnd.key(5)
    C = jrnd.normal(key, (7, 4))
    factor = jrnd.normal(jrnd.fold_in(key, 1), (4, 4))
    cov_full = factor @ factor.T + 1e-2 * jnp.eye(4)
    chex.assert_trees_all_close(
        quadratic_diag(C, cov_full),
        jnp.diag(C @ cov_full @ C.T),
        rtol=1e-5,
        atol=1e-5,
    )
    diag_var = jnp.array([0.2, 0.5, 1.1, 0.7])
    chex.assert_trees_all_close(
        quadratic_diag(C, diag_var),
        jnp.diag(C @ jnp.diag(diag_var) @ C.T),
        rtol=1e-5,
        atol=1e-5,
    )
    cov_batched = jnp.stack([cov_full, 2.0 * cov_full], axis=0)
    chex.assert_trees_all_close(
        quadratic_diag(C, cov_batched),
        jnp.stack(
            [jnp.diag(C @ cov_full @ C.T), jnp.diag(C @ (2.0 * cov_full) @ C.T)],
            axis=0,
        ),
        rtol=1e-5,
        atol=1e-5,
    )


def test_gaussian_eloglik_matches_dense_mvn():
    key = jrnd.key(7)
    state_dim, observation_dim = 4, 6
    conf = _gaussian_conf(state_dim, observation_dim)
    observation = GLM(conf, key)
    approx = MVN(dim=state_dim, rank=state_dim)
    mean_z = jrnd.normal(jrnd.key(8), (state_dim,))
    factor = jrnd.normal(jrnd.key(9), (state_dim, state_dim))
    cov_z = factor @ factor.T + 0.1 * jnp.eye(state_dim)
    moment = approx.pack(mean_z, cov_z)
    y = jrnd.normal(jrnd.key(10), (observation_dim,))

    ll = observation.eloglik(key, jnp.array(0), moment, y, approx, mc_size=1)

    mean_y = observation.readout(jnp.array(0), mean_z)
    C = observation.readout.weight
    r = observation.likelihood.cov()
    sigma_y = jnp.diag(r) + C @ cov_z @ C.T
    delta = y - mean_y
    sign, logdet = jnp.linalg.slogdet(sigma_y)
    assert sign > 0
    expected = -0.5 * (
        observation_dim * jnp.log(2.0 * jnp.pi)
        + logdet
        + delta @ jnp.linalg.solve(sigma_y, delta)
    )
    chex.assert_trees_all_close(ll, expected, rtol=1e-5, atol=1e-5)


def test_observation_moment_likelihood_dispatch_and_approx_forwarding():
    """XFADS dispatches via supports_moment_likelihood and honors passed approx."""

    class _FallbackObs(Observation):
        def __init__(self, conf, key):
            del key
            self.conf = conf

        def eloglik(self, key, t, moment, y, approx, mc_size):
            del key, t, y, mc_size
            mean, _ = approx.unpack(moment)
            return jnp.sum(mean)

        def initialize(self, t, y, u, c):
            del t, y, u, c
            return self

    def _base_conf(obs_conf):
        return OmegaConf.create({
            "mode": "smooth",
            "observation_dim": 3,
            "state_dim": 2,
            "dynamics": "Identity",
            "integrator": "Identity",
            "approx": "MVN",
            "approx_kwargs": {},
            "mc_size": 2,
            "seed": 0,
            "dropout": 0.0,
            "dyn_conf": {"input_dim": 0, "context_dim": 0},
            "enc_conf": {"width": 8, "depth": 1, "dropout": None},
            "obs_conf": obs_conf,
        })

    # Momentless Observation works with identity dynamics via eloglik fallback.
    model_fb = XFADS(_base_conf({"model": "_FallbackObs"}), jrnd.key(0))
    assert not model_fb.observation.supports_moment_likelihood
    with pytest.raises(NotImplementedError, match="eloglik_moments"):
        model_fb.observation.eloglik_moments(
            jnp.asarray(0), jnp.zeros((2,)), jnp.eye(2), jnp.zeros((3,))
        )

    approx_diag = MVN(dim=2, rank=0)
    mean_diag = jnp.array([1.5, -0.5])
    moment_diag = approx_diag.pack(mean_diag, jnp.eye(2))
    y = jnp.zeros((3,))
    val_fb = model_fb.eloglik(
        jrnd.key(1), jnp.asarray(0), moment_diag, y, approx_diag, mc_size=2
    )
    chex.assert_trees_all_close(val_fb, jnp.sum(mean_diag))

    # Moment-capable GLM uses supports_moment_likelihood and honors passed approx.
    model_glm = XFADS(
        _base_conf({
            "model": "GLM",
            "likelihood": "Gaussian",
            "cov": [0.5] * 3,
            "norm_readout": False,
            "readout_init": None,
        }),
        jrnd.key(0),
    )
    assert model_glm.observation.supports_moment_likelihood
    ll_via_model = model_glm.eloglik(
        jrnd.key(1), jnp.asarray(0), moment_diag, y, approx_diag, mc_size=2
    )
    mean_u, cov_u = approx_diag.unpack(moment_diag)
    ll_direct = model_glm.observation.eloglik_moments(jnp.asarray(0), mean_u, cov_u, y)
    chex.assert_trees_all_close(ll_via_model, ll_direct, rtol=0.0, atol=1e-6)
