import chex
import equinox as eqx
import jax
import pytest
from conftest import make_model_conf, make_sample_data
from jax import numpy as jnp
from jax import random as jrnd
from omegaconf import OmegaConf

from jaxfads import XFADS
from jaxfads.base import Observation
from jaxfads.constraints import _EPS
from jaxfads.distributions import MVN
from jaxfads.observations import (
    _LIKELIHOODS,
    GLM,
    Gaussian,
    quadratic_diag,
    register_likelihood,
)
from jaxfads.training import batch_loss


def _poisson_conf(latent_dim: int, observation_dim: int, *, n_steps: int = 0):
    return OmegaConf.create({
        "model": "GLM",
        "latent_dim": latent_dim,
        "observation_dim": observation_dim,
        "n_steps": n_steps,
        "norm_readout": False,
        "likelihood": "Poisson",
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


def test_gaussian_eloglik_matches_expected_log_prob():
    """Gaussian.eloglik computes exact E_q[log p(y|z)], matching Monte Carlo."""
    key = jrnd.key(7)
    state_dim, observation_dim = 4, 6
    conf = _gaussian_conf(state_dim, observation_dim)
    conf.cov = [0.25] * observation_dim
    observation = GLM(conf, key)
    approx = MVN(dim=state_dim, rank=state_dim)
    mean_z = jrnd.normal(jrnd.key(8), (state_dim,))
    factor = jrnd.normal(jrnd.key(9), (state_dim, state_dim))
    cov_z = factor @ factor.T + 0.2 * jnp.eye(state_dim)
    moment = approx.pack(mean_z, cov_z)
    y = jrnd.normal(jrnd.key(10), (observation_dim,))

    ll = observation.eloglik(key, jnp.array(0), moment, y, approx, mc_size=1)

    mean_y = observation.readout(jnp.array(0), mean_z)
    C = observation.readout.weight
    r = observation.likelihood.cov()
    # Exact closed-form E_q[log N(y; Cz + b, diag(r))]
    with jax.default_matmul_precision("highest"):
        dense_diag = jnp.diag(C @ cov_z @ C.T)
    expected = -0.5 * jnp.sum(
        jnp.log(2.0 * jnp.pi * r) + ((y - mean_y) ** 2 + dense_diag) / r
    )
    chex.assert_trees_all_close(ll, expected, rtol=1e-5, atol=1e-5)

    # Disambiguate from the marginalized log E_q[p(y|z)] via Monte Carlo.
    z_mc = approx.sample_by_moment(jrnd.key(11), moment, mc_size=50_000)
    my_mc = jax.vmap(lambda z: observation.readout(jnp.array(0), z))(z_mc)
    mc_ll = jnp.mean(
        -0.5
        * jnp.sum(
            jnp.log(2.0 * jnp.pi * r) + (y[None, :] - my_mc) ** 2 / r[None, :],
            axis=-1,
        )
    )
    chex.assert_trees_all_close(ll, mc_ll, rtol=1e-2, atol=5e-2)

    # Strict Jensen gap vs marginalized log N(y; mean_y, R + C Cov(z) C^T).
    sigma_y = jnp.diag(r) + C @ cov_z @ C.T
    delta = y - mean_y
    _, logdet = jnp.linalg.slogdet(sigma_y)
    marginal_ll = -0.5 * (
        observation_dim * jnp.log(2.0 * jnp.pi)
        + logdet
        + delta @ jnp.linalg.solve(sigma_y, delta)
    )
    assert float(ll) < float(marginal_ll)


@pytest.mark.parametrize("likelihood", ["Poisson", "Gaussian"])
def test_eloglik_masks_missing_observations_with_finite_grads(likelihood):
    """Non-finite entries in y are omitted from ELBO with finite gradients."""
    conf = make_model_conf(
        observation_dim=5, state_dim=2, likelihood=likelihood, readout_init=None
    )
    model = XFADS(conf, jrnd.key(0))
    t, y, u, c = make_sample_data(
        n_trials=2, n_steps=5, observation_dim=5, likelihood=likelihood, seed=1
    )
    # Mix a full missing time step and a partial missing coordinate.
    y_missing = y.at[0, 2, :].set(jnp.nan).at[1, 3, 1].set(jnp.nan)

    # Verify direct per-entry omission matches exact subset sum.
    mean_z = jnp.zeros((2,))
    cov_z = jnp.eye(2)
    ll_partial = model.observation.eloglik_moments(
        jnp.asarray(0), mean_z, cov_z, y_missing[1, 3]
    )
    ll_all_nan = model.observation.eloglik_moments(
        jnp.asarray(0), mean_z, cov_z, y_missing[0, 2]
    )
    chex.assert_trees_all_close(ll_all_nan, jnp.asarray(0.0), atol=0.0)
    chex.assert_tree_all_finite(ll_partial)

    loss, grads = eqx.filter_value_and_grad(
        lambda m: batch_loss(m, (t, y_missing, u, c), jrnd.key(2))
    )(model)
    chex.assert_tree_all_finite(loss)
    chex.assert_tree_all_finite(eqx.filter(grads, eqx.is_inexact_array))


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

    # Momentless Observation works with identity dynamics via eloglik fallback.
    model_fb = XFADS(
        make_model_conf(
            observation_dim=3,
            state_dim=2,
            mc_size=2,
            enc_conf={"dropout": None},
            obs_conf={"model": "_FallbackObs"},
        ),
        jrnd.key(0),
    )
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
        make_model_conf(
            observation_dim=3,
            state_dim=2,
            likelihood="Gaussian",
            obs_cov=0.5,
            readout_init=None,
            mc_size=2,
            enc_conf={"dropout": None},
        ),
        jrnd.key(0),
    )
    assert model_glm.observation.supports_moment_likelihood
    ll_via_model = model_glm.eloglik(
        jrnd.key(1), jnp.asarray(0), moment_diag, y, approx_diag, mc_size=2
    )
    mean_u, cov_u = approx_diag.unpack(moment_diag)
    ll_direct = model_glm.observation.eloglik_moments(jnp.asarray(0), mean_u, cov_u, y)
    chex.assert_trees_all_close(ll_via_model, ll_direct, rtol=0.0, atol=1e-6)

    with pytest.raises(NotImplementedError, match="supports only MVN"):
        model_glm.observation.validate_approx(object())  # type: ignore[arg-type]


def test_register_likelihood_enables_custom_glm_likelihood(monkeypatch):
    """Custom likelihoods registered via register_likelihood resolve in GLM."""
    monkeypatch.setitem(_LIKELIHOODS, "_dummy_lik", None)
    monkeypatch.delitem(_LIKELIHOODS, "_dummy_lik")

    @register_likelihood("_dummy_lik")
    class _DummyLikelihood:
        def __init__(self, conf, key):
            del conf, key

        @staticmethod
        def link(y):
            return y

        @staticmethod
        def link_weight(weight, bias):
            del bias
            return weight

        def eloglik_moments(self, t, mean, cov, y, readout):
            del t, mean, cov, y, readout
            return jnp.asarray(42.0)

    conf = OmegaConf.create({
        "model": "GLM",
        "latent_dim": 2,
        "observation_dim": 3,
        "norm_readout": False,
        "likelihood": "_dummy_lik",
    })
    obs = GLM(conf, jrnd.key(0))
    ll = obs.eloglik_moments(
        jnp.asarray(0), jnp.zeros((2,)), jnp.eye(2), jnp.zeros((3,))
    )
    chex.assert_trees_all_close(ll, jnp.asarray(42.0))
