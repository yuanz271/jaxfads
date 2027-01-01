import chex
import equinox as eqx
import jax
import pytest
from conftest import make_model_conf, make_sample_data
from jax import numpy as jnp
from jax import random as jrnd
from omegaconf import OmegaConf

from jaxfads import XFADS
from jaxfads._obs_init import _fa_weight, _pairwise_sample_covariance
from jaxfads.base import Observation
from jaxfads.constraints import _EPS
from jaxfads.distributions import MVN
from jaxfads.observations import (
    _LIKELIHOODS,
    GLM,
    Gaussian,
    estimate_gaussian_obs_cov,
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
    g_conf.readout_init_conf = {"obs_noise_var": 0.0}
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


def test_fa_weight_pairwise_centered_covariance_matches_sample_covariance():
    """Pairwise FA covariance must use each pair's overlap mean and count."""
    y = jnp.array([
        [0.0, 0.0],
        [1.0, 1.0],
        [100.0, jnp.nan],
        [jnp.nan, 100.0],
    ])
    global_mean = jnp.array([101.0 / 3.0, 101.0 / 3.0])
    C = _fa_weight(y - global_mean, latent_dim=2, obs_noise_var=0.0)
    cov_est = C @ C.T
    expected = jnp.array([
        [3300.333333, 0.5],
        [0.5, 3300.333333],
    ])
    chex.assert_trees_all_close(cov_est, expected, rtol=1e-4, atol=1e-2)


@pytest.mark.parametrize("offset", [1e4, 1e5, 1e6])
def test_pairwise_sample_covariance_stable_for_large_offsets(offset):
    """Overlap covariance must be accurate without O(mean^2) cancellation."""
    y = jnp.array(
        [
            [0.0, 0.0],
            [1.0, 1.0],
            [offset, jnp.nan],
            [jnp.nan, offset],
        ],
        dtype=jnp.float32,
    )
    valid = jnp.isfinite(y)
    mean = jnp.sum(jnp.where(valid, y, 0.0), axis=0) / jnp.sum(valid, axis=0)
    y_centered = jnp.where(valid, y - mean, jnp.nan)
    cov = _pairwise_sample_covariance(y_centered)
    chex.assert_trees_all_close(cov[0, 1], jnp.asarray(0.5), atol=1e-2)


def test_fa_weight_clips_indefinite_pairwise_covariance():
    """Uneven missingness can yield indefinite pairwise covariance; C stays finite."""
    y = jnp.array([
        [0.0, 0.0, jnp.nan],
        [1.0, 1.0, jnp.nan],
        [jnp.nan, 0.0, 0.0],
        [jnp.nan, 1.0, 1.0],
    ])
    valid = jnp.isfinite(y)
    mean = jnp.sum(jnp.where(valid, y, 0.0), axis=0) / jnp.sum(valid, axis=0)
    y_centered = jnp.where(valid, y - mean, jnp.nan)
    cov = _pairwise_sample_covariance(y_centered)
    assert float(jnp.min(jnp.linalg.eigvalsh(cov))) < 0.0
    C = _fa_weight(y_centered, latent_dim=2, obs_noise_var=0.0)
    chex.assert_tree_all_finite(C)


def test_fa_weight_pairwise_covariance_matches_complete_data_sample_cov():
    """Complete data keep the standard sample covariance semantics."""
    key = jrnd.key(70)
    y = jrnd.normal(key, (16, 5, 4))
    y_centered = y - jnp.mean(y, axis=(0, 1))
    C = _fa_weight(y_centered, latent_dim=4, obs_noise_var=0.0)
    y_flat = y_centered.reshape(-1, 4)
    sample_cov = y_flat.T @ y_flat / (y_flat.shape[0] - 1)
    chex.assert_trees_all_close(C @ C.T, sample_cov, rtol=1e-4, atol=1e-3)


def test_fa_weight_zero_pads_when_latent_dim_exceeds_obs_dim():
    """FA loading matrix has shape (obs_dim, latent_dim) with zero extra columns."""
    y = jrnd.normal(jrnd.key(80), (16, 5, 2))
    y_centered = y - jnp.mean(y, axis=(0, 1))
    C = _fa_weight(y_centered, latent_dim=4, obs_noise_var=0.0)
    chex.assert_shape(C, (2, 4))
    chex.assert_tree_all_finite(C)
    chex.assert_trees_all_close(C[:, 2:], jnp.zeros((2, 2)), atol=0.0, rtol=0.0)

    y_flat = y_centered.reshape(-1, 2)
    sample_cov = y_flat.T @ y_flat / (y_flat.shape[0] - 1)
    chex.assert_trees_all_close(C[:, :2] @ C[:, :2].T, sample_cov, rtol=1e-4, atol=1e-3)


def test_xfads_initialize_fa_pads_when_latent_dim_exceeds_observation_dim():
    """XFADS.initialize handles latent_dim > observation_dim for Identity and HM."""
    obs_dim, n_trials, n_steps = 2, 8, 6
    data = make_sample_data(
        n_trials=n_trials,
        n_steps=n_steps,
        observation_dim=obs_dim,
        likelihood="Gaussian",
        seed=17,
    )

    conf_identity = make_model_conf(
        state_dim=5,
        observation_dim=obs_dim,
        dynamics="Identity",
        integrator="Identity",
        likelihood="Gaussian",
        obs_cov=0.5,
        readout_init="fa",
        mc_size=2,
        enc_conf={"dropout": None},
        obs_conf={"noise_init": "configured"},
    )
    model_identity = XFADS(conf_identity, jrnd.key(0)).initialize(*data)
    weight_identity = model_identity.observation.readout.weight
    chex.assert_shape(weight_identity, (obs_dim, 5))
    chex.assert_tree_all_finite(weight_identity)
    chex.assert_trees_all_close(
        weight_identity[:, obs_dim:], jnp.zeros((obs_dim, 3)), atol=0.0, rtol=0.0
    )

    kernels = [
        {"sigma": 1.0, "rho": 0.5, "omega": 0.0, "order": 0},
        {"sigma": 1.0, "rho": 0.5, "omega": 0.0, "order": 0},
        {"sigma": 1.0, "rho": 0.5, "omega": 0.0, "order": 0},
    ]
    conf_hm = make_model_conf(
        state_dim=3,
        observation_dim=obs_dim,
        dynamics="HidaMatern",
        integrator="Identity",
        likelihood="Gaussian",
        obs_cov=0.5,
        readout_init="fa",
        mc_size=2,
        dyn_conf={"dt": 0.04, "kernels": kernels},
        enc_conf={"dropout": None},
        obs_conf={"noise_init": "configured"},
    )
    model_hm = XFADS(conf_hm, jrnd.key(0)).initialize(*data)
    weight_hm = model_hm.observation.readout.weight
    chex.assert_shape(weight_hm, (obs_dim, 3))
    chex.assert_tree_all_finite(weight_hm)
    chex.assert_trees_all_close(
        weight_hm[:, obs_dim:], jnp.zeros((obs_dim, 1)), atol=0.0, rtol=0.0
    )


def test_estimate_gaussian_obs_cov_returns_support_and_rice_fallbacks():
    """Estimator reports channel support and uses Rice when lag-2 is absent."""
    y = jnp.array([
        [
            [0.0, 0.0, 0.0],
            [jnp.nan, 2.0, 1.0],
            [20.0, jnp.nan, 2.0],
        ]
    ])
    r_est, supported = estimate_gaussian_obs_cov(y)
    chex.assert_trees_all_equal(supported, jnp.array([False, True, True]))
    # Channel 0 has no adjacent pair (only a lag-2 pair): unsupported.
    # Channel 1 has one adjacent pair (diff 2) and no lag-2 pair: Rice = 2.
    chex.assert_trees_all_close(r_est[1], jnp.asarray(2.0), atol=1e-5)
    # Channel 2 has adjacent and lag-2 pairs: nugget path (floor 0.05 * 0.5).
    chex.assert_trees_all_close(r_est[2], jnp.asarray(0.025), atol=1e-5)


def test_estimate_gaussian_obs_cov_t2_returns_rice_first_difference():
    """T == 2 returns the documented Rice estimate without min(var_y) clipping."""
    y = jnp.array([[[0.0], [2.0]]])
    r_est, supported = estimate_gaussian_obs_cov(y)
    assert bool(supported[0])
    chex.assert_trees_all_close(r_est, jnp.array([2.0]), atol=1e-6)


def test_estimate_gaussian_obs_cov_t1_returns_zeros_unsupported():
    """T < 2 has no adjacent pairs: zeros with unsupported mask."""
    y = jnp.array([[[1.0, 2.0]]])
    r_est, supported = estimate_gaussian_obs_cov(y)
    chex.assert_trees_all_close(r_est, jnp.zeros(2), atol=0.0, rtol=0.0)
    assert not bool(jnp.any(supported))


def test_estimate_gaussian_obs_cov_ignores_isolated_outlier():
    """An isolated finite 1e6 outlier does not enter adjacency-supported moments."""
    key = jrnd.key(33)
    n_trials, n_steps, obs_dim = 16, 6, 2
    y = jrnd.normal(key, (n_trials, n_steps, obs_dim))
    # Isolate trial 0 step 2 of channel 0 by making both temporal neighbors NaN.
    y_base = (
        y.at[0, 1, 0].set(jnp.nan).at[0, 2, 0].set(jnp.nan).at[0, 3, 0].set(jnp.nan)
    )
    r_base, supported_base = estimate_gaussian_obs_cov(y_base)
    y_outlier = y_base.at[0, 2, 0].set(1e6)
    r_outlier, supported_outlier = estimate_gaussian_obs_cov(y_outlier)

    chex.assert_trees_all_equal(supported_base, supported_outlier)
    chex.assert_trees_all_close(r_outlier, r_base, atol=0.0, rtol=0.0)
    chex.assert_tree_all_finite(r_outlier)


@pytest.mark.parametrize(
    "values,expected",
    [
        # Sudden ramp then plateau: var_y - sig_var < 0.05 * r_diff, so the
        # lower safe-clip floor is returned.
        ([0.0, 100.0, 200.0, 200.0], 166.66667),
        # Alternating sparse jump: var_y - sig_var == var_y, clamped at var_y.
        ([0.0, 100.0, 0.0, 100.0], 2500.0),
    ],
)
def test_estimate_gaussian_obs_cov_sparse_jump_clips_safely(values, expected):
    """Sparse jumps stay finite and respect the safe clip bounds."""
    y = jnp.array(values).reshape(1, len(values), 1)
    r_est, supported = estimate_gaussian_obs_cov(y)
    assert bool(supported[0])
    chex.assert_tree_all_finite(r_est)
    chex.assert_trees_all_close(r_est[0], jnp.asarray(expected), rtol=1e-4, atol=1e-3)
    assert float(r_est[0]) <= float(jnp.var(y)) + 1e-3


def test_gaussian_initialize_retains_current_cov_on_unsupported_channels():
    """Unsupported channels keep current covariance, not configured value."""
    conf = _gaussian_conf(latent_dim=1, observation_dim=2)
    conf.cov = [0.5, 0.5]
    g = Gaussian(conf, jrnd.key(0)).with_cov(jnp.array([2.0, 3.0]))
    y = jnp.array([[[0.0, 0.0], [jnp.nan, 1.0], [20.0, 2.0]]])
    g_init = g.initialize(
        jnp.zeros((1, 3)), y, jnp.zeros((1, 3, 0)), jnp.zeros((1, 3, 0))
    )
    cov = g_init.cov()
    chex.assert_trees_all_close(cov[0], jnp.asarray(2.0), atol=1e-5)
    assert float(cov[1]) < 3.0


def test_gaussian_initialize_preserves_raw_free_parameter_when_unsupported():
    """Unsupported channels preserve raw unconstrained parameters exactly."""
    conf = _gaussian_conf(latent_dim=1, observation_dim=2)
    conf.cov = [0.5, 0.5]
    g = Gaussian(conf, jrnd.key(0))
    raw = jnp.asarray([-100.0, -200.0])
    g = eqx.tree_at(lambda leaf: leaf.unconstrained_cov, g, raw)
    y = jnp.array([[[0.0, 0.0], [jnp.nan, 1.0], [20.0, 2.0]]])
    g_init = g.initialize(
        jnp.zeros((1, 3)), y, jnp.zeros((1, 3, 0)), jnp.zeros((1, 3, 0))
    )
    chex.assert_trees_all_close(g_init.unconstrained_cov[0], raw[0], atol=0.0, rtol=0.0)
    assert float(g_init.unconstrained_cov[1]) != float(raw[1])


def test_gaussian_noise_init_validation():
    """Unknown noise_init values fail fast at observation construction."""
    conf = _gaussian_conf(latent_dim=1, observation_dim=2)
    conf.noise_init = "bogus"
    with pytest.raises(ValueError, match="Unknown noise_init"):
        Gaussian(conf, jrnd.key(0))


@pytest.mark.parametrize("noise_init", ["estimate", "configured"])
@pytest.mark.parametrize("cov_value", [0.5, [0.5]])
def test_gaussian_scalar_and_singleton_cov_broadcast(cov_value, noise_init):
    """Scalar and length-1 cov broadcast at construction, with_cov, and initialize."""
    conf = _gaussian_conf(latent_dim=1, observation_dim=3)
    conf.cov = cov_value
    conf.noise_init = noise_init
    g = Gaussian(conf, jrnd.key(0))
    chex.assert_shape(g.unconstrained_cov, (3,))
    chex.assert_trees_all_close(g.cov(), jnp.full((3,), 0.5), atol=1e-5)

    update = 0.25 if isinstance(cov_value, float) else [0.25]
    g_scalar_update = g.with_cov(update)
    chex.assert_shape(g_scalar_update.unconstrained_cov, (3,))
    chex.assert_trees_all_close(g_scalar_update.cov(), jnp.full((3,), 0.25), atol=1e-5)

    g_array_update = g.with_cov(jnp.asarray([0.25]))
    chex.assert_shape(g_array_update.unconstrained_cov, (3,))
    chex.assert_trees_all_close(g_array_update.cov(), jnp.full((3,), 0.25), atol=1e-5)

    vec = jnp.asarray([0.1, 0.2, 0.3])
    g_vec = g.with_cov(vec)
    chex.assert_trees_all_close(g_vec.cov(), vec, atol=1e-5)

    y = jnp.zeros((2, 4, 3))
    g_init = g.initialize(
        jnp.broadcast_to(jnp.arange(4), (2, 4)),
        y,
        jnp.zeros((2, 4, 0)),
        jnp.zeros((2, 4, 0)),
    )
    chex.assert_shape(g_init.unconstrained_cov, (3,))
    if noise_init == "configured":
        chex.assert_trees_all_close(g_init.cov(), jnp.full((3,), 0.5), atol=1e-5)
    else:
        chex.assert_tree_all_finite(g_init.cov())


def test_gaussian_invalid_cov_length_raises_at_public_boundaries():
    conf = _gaussian_conf(latent_dim=1, observation_dim=3)
    conf.cov = [0.1, 0.2]
    with pytest.raises(ValueError):
        Gaussian(conf, jrnd.key(0))

    conf.cov = [0.5, 0.5, 0.5]
    g = Gaussian(conf, jrnd.key(0))
    with pytest.raises(ValueError):
        g.with_cov(jnp.asarray([0.1, 0.2]))


def test_gaussian_configured_initialize_restores_configured_cov():
    """Configured policy resets drifted covariance back to obs_conf.cov."""
    conf = _gaussian_conf(latent_dim=1, observation_dim=2)
    conf.cov = [0.5, 1.5]
    conf.noise_init = "configured"
    g = Gaussian(conf, jrnd.key(0)).with_cov(jnp.array([3.0, 4.0]))
    t = jnp.broadcast_to(jnp.arange(6), (4, 6))
    y = jnp.zeros((4, 6, 2))
    initialized = g.initialize(t, y, jnp.zeros((4, 6, 0)), jnp.zeros((4, 6, 0)))
    chex.assert_trees_all_close(initialized.cov(), jnp.asarray([0.5, 1.5]), atol=1e-5)


def test_gaussian_noise_init_modes_and_fa_readout_alignment():
    """Configured vs estimated R select the likelihood covariance used by FA."""
    key = jrnd.key(71)
    n_trials, n_steps, obs_dim = 32, 60, 4
    t_grid = jnp.arange(n_steps) * 0.05
    phases = jrnd.uniform(key, (n_trials, 1), maxval=2.0 * jnp.pi)
    z = jnp.sqrt(2.0) * jnp.stack(
        [jnp.cos(t_grid[None, :] + phases), jnp.sin(t_grid[None, :] + phases)],
        axis=-1,
    )
    C_true = jnp.array([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7], [0.7, -0.7]])
    r_true = jnp.array([0.25, 1.0, 2.0, 4.0])
    noise = jrnd.normal(jrnd.key(72), (n_trials, n_steps, obs_dim)) * jnp.sqrt(r_true)
    y = z @ C_true.T + noise
    t = jnp.broadcast_to(jnp.arange(n_steps), (n_trials, n_steps))
    u = jnp.zeros((n_trials, n_steps, 0))
    c = jnp.zeros((n_trials, n_steps, 0))
    bias = jnp.mean(y, axis=(0, 1))

    # Default "estimate" mode: likelihood uses model-free R; FA aligns to it.
    conf_est = _gaussian_conf(latent_dim=2, observation_dim=obs_dim)
    conf_est.cov = [7.0] * obs_dim
    glm_est = GLM(conf_est, jrnd.key(0)).initialize(t, y, u, c)
    r_est = glm_est.likelihood.cov()
    chex.assert_trees_all_close(r_est, r_true, rtol=0.2, atol=0.2)
    expected_est = _fa_weight(y - bias, latent_dim=2, obs_noise_var=r_est)
    chex.assert_trees_all_close(glm_est.readout.weight, expected_est, atol=1e-5)
    stale_w = _fa_weight(y - bias, latent_dim=2, obs_noise_var=7.0)
    assert float(jnp.max(jnp.abs(glm_est.readout.weight - stale_w))) > 1e-3

    # "configured" mode: likelihood keeps configured R; FA aligns to it.
    r_conf = jnp.array([3.0, 0.1, 5.0, 0.2])
    conf_cfg = _gaussian_conf(latent_dim=2, observation_dim=obs_dim)
    conf_cfg.cov = r_conf.tolist()
    conf_cfg.noise_init = "configured"
    glm_cfg = GLM(conf_cfg, jrnd.key(0)).initialize(t, y, u, c)
    chex.assert_trees_all_close(glm_cfg.likelihood.cov(), r_conf, atol=1e-5)
    expected_cfg = _fa_weight(y - bias, latent_dim=2, obs_noise_var=r_conf)
    chex.assert_trees_all_close(glm_cfg.readout.weight, expected_cfg, atol=1e-5)

    # Explicit readout_init_conf override still takes precedence.
    conf_override = _gaussian_conf(latent_dim=2, observation_dim=obs_dim)
    conf_override.cov = r_conf.tolist()
    conf_override.noise_init = "configured"
    conf_override.readout_init_conf = {"obs_noise_var": 2.5}
    glm_override = GLM(conf_override, jrnd.key(0)).initialize(t, y, u, c)
    chex.assert_trees_all_close(glm_override.likelihood.cov(), r_conf, atol=1e-5)
    expected_override = _fa_weight(y - bias, latent_dim=2, obs_noise_var=2.5)
    chex.assert_trees_all_close(
        glm_override.readout.weight, expected_override, atol=1e-5
    )


def test_estimate_gaussian_obs_cov_recovers_heteroscedastic_noise():
    """Model-free lag-1/2 nugget recovers per-channel R on noisy oscillations."""
    key = jrnd.key(42)
    n_trials, n_steps, obs_dim = 64, 200, 4
    dt = 0.05
    t_grid = jnp.arange(n_steps) * dt
    phases = jrnd.uniform(key, (n_trials, 1), maxval=2.0 * jnp.pi)
    z = jnp.sqrt(2.0) * jnp.stack(
        [jnp.cos(t_grid[None, :] + phases), jnp.sin(t_grid[None, :] + phases)], axis=-1
    )
    C = jnp.array([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7], [0.7, -0.7]])
    r_true = jnp.array([0.25, 1.0, 4.0, 9.0])
    noise = jrnd.normal(jrnd.key(43), (n_trials, n_steps, obs_dim)) * jnp.sqrt(r_true)
    y = z @ C.T + noise

    r_est, supported = estimate_gaussian_obs_cov(y)
    chex.assert_shape(r_est, (obs_dim,))
    assert bool(jnp.all(supported))
    chex.assert_trees_all_close(r_est, r_true, rtol=0.1, atol=0.1)

    # Also verify Gaussian.initialize and GLM.initialize propagate model-free R
    # even when conf.cov starts badly miscalibrated.
    conf = _gaussian_conf(latent_dim=2, observation_dim=obs_dim)
    conf.cov = [1e-3] * obs_dim
    glm = GLM(conf, jrnd.key(0))
    t = jnp.broadcast_to(jnp.arange(n_steps), (n_trials, n_steps))
    u = jnp.zeros((n_trials, n_steps, 0))
    c = jnp.zeros((n_trials, n_steps, 0))
    glm_init = glm.initialize(t, y, u, c)
    chex.assert_trees_all_close(glm_init.likelihood.cov(), r_true, rtol=0.1, atol=0.1)

    # FA readout should subtract the model-free R (not stale conf.cov=1e-3),
    # yielding much closer loading scale than zero-noise PCA.
    conf_pca = _gaussian_conf(latent_dim=2, observation_dim=obs_dim)
    conf_pca.readout_init_conf = {"obs_noise_var": 0.0}
    glm_pca = GLM(conf_pca, jrnd.key(0)).initialize(t, y, u, c)
    true_norm = float(jnp.linalg.norm(C))
    err_mf = abs(float(jnp.linalg.norm(glm_init.readout.weight)) - true_norm)
    err_pca = abs(float(jnp.linalg.norm(glm_pca.readout.weight)) - true_norm)
    assert err_mf < 0.25 * err_pca


def test_gaussian_initialize_handles_missing_and_short_sequences():
    """Model-free R init handles NaNs, all-NaN channels, T==2, and T==1 safely."""
    obs_dim = 3
    conf = _gaussian_conf(latent_dim=1, observation_dim=obs_dim)
    conf.cov = [0.5, 0.5, 0.5]
    g = Gaussian(conf, jrnd.key(0))

    # T == 1: no-op
    y1 = jrnd.normal(jrnd.key(1), (4, 1, obs_dim)) * 3.0
    g1 = g.initialize(jnp.zeros((4, 1)), y1, jnp.zeros((4, 1, 0)), jnp.zeros((4, 1, 0)))
    chex.assert_trees_all_close(g1.cov(), g.cov())

    # T == 2: Rice difference estimator (unclipped second difference)
    n_trials = 2048
    y2 = jrnd.normal(jrnd.key(2), (n_trials, 2, obs_dim)) * 2.0
    g2 = g.initialize(
        jnp.broadcast_to(jnp.arange(2), (n_trials, 2)),
        y2,
        jnp.zeros((n_trials, 2, 0)),
        jnp.zeros((n_trials, 2, 0)),
    )
    chex.assert_trees_all_close(g2.cov(), jnp.full((obs_dim,), 4.0), rtol=0.2)

    # Missing entries + one completely NaN channel keeps prior on dead channel
    y_nan = jrnd.normal(jrnd.key(3), (64, 20, obs_dim)) * 2.0
    y_nan = y_nan.at[:, :, 2].set(jnp.nan).at[0, 5, 0].set(jnp.nan)
    gn = g.initialize(
        jnp.broadcast_to(jnp.arange(20), (64, 20)),
        y_nan,
        jnp.zeros((64, 20, 0)),
        jnp.zeros((64, 20, 0)),
    )
    chex.assert_tree_all_finite(gn.cov())
    chex.assert_trees_all_close(gn.cov()[:2], jnp.full((2,), 4.0), rtol=0.2)
    chex.assert_trees_all_close(gn.cov()[2], g.cov()[2])


def test_gaussian_initialize_preserves_configured_noise_for_single_observation():
    """A channel with one finite observation keeps its configured noise."""
    obs_dim = 3
    conf = _gaussian_conf(latent_dim=1, observation_dim=obs_dim)
    conf.cov = [0.4, 0.6, 0.8]
    g = Gaussian(conf, jrnd.key(0))

    n_trials, n_steps = 4, 6
    y = jnp.full((n_trials, n_steps, obs_dim), jnp.nan)
    y = y.at[:, :, 1].set(jrnd.normal(jrnd.key(1), (n_trials, n_steps)) * 3.0)
    y = y.at[1, 2, 0].set(5.0)

    g_init = g.initialize(
        jnp.broadcast_to(jnp.arange(n_steps), (n_trials, n_steps)),
        y,
        jnp.zeros((n_trials, n_steps, 0)),
        jnp.zeros((n_trials, n_steps, 0)),
    )
    cov = g_init.cov()
    chex.assert_trees_all_close(cov[0], jnp.asarray(0.4, dtype=cov.dtype), atol=1e-5)
    chex.assert_trees_all_close(cov[2], jnp.asarray(0.8, dtype=cov.dtype), atol=1e-5)
    assert float(cov[1]) > 1.0
    assert float(cov[0]) > 1e-3

    # GLM.initialize propagates the retained likelihood noise to FA readout init.
    glm = GLM(conf, jrnd.key(0)).initialize(
        jnp.broadcast_to(jnp.arange(n_steps), (n_trials, n_steps)),
        y,
        jnp.zeros((n_trials, n_steps, 0)),
        jnp.zeros((n_trials, n_steps, 0)),
    )
    chex.assert_trees_all_close(
        glm.likelihood.cov()[0], jnp.asarray(0.4, dtype=cov.dtype), atol=1e-5
    )
    chex.assert_tree_all_finite(glm.readout.weight)


@pytest.mark.parametrize("likelihood", ["Gaussian", "Poisson"])
@pytest.mark.parametrize("n_steps", [0, 8])
def test_glm_initialize_handles_missing_observations(likelihood, n_steps):
    """GLM.initialize masks NaNs consistently across bias, FA readout, and R."""
    latent_dim, obs_dim, n_trials, t_obs, t_tot = 2, 5, 16, 5, 8
    z = jrnd.normal(jrnd.key(20), (n_trials, t_tot, latent_dim))
    c_true = 0.5 * jrnd.normal(jrnd.key(21), (obs_dim, latent_dim))
    if likelihood == "Poisson":
        y_full = jrnd.poisson(jrnd.key(22), 4.0 * jnp.exp(z @ c_true.T)).astype(
            jnp.float32
        )
        conf_full = _poisson_conf(latent_dim, obs_dim, n_steps=n_steps)
        conf_pre = _poisson_conf(latent_dim, obs_dim, n_steps=(t_obs if n_steps else 0))
    else:
        y_full = z @ c_true.T + 0.3 * jrnd.normal(
            jrnd.key(22), (n_trials, t_tot, obs_dim)
        )
        conf_full = _gaussian_conf(latent_dim, obs_dim, n_steps=n_steps)
        conf_pre = _gaussian_conf(
            latent_dim, obs_dim, n_steps=(t_obs if n_steps else 0)
        )

    t_full = jnp.broadcast_to(jnp.arange(t_tot), (n_trials, t_tot))
    u_full = jnp.zeros((n_trials, t_tot, 0))
    c_full = jnp.zeros((n_trials, t_tot, 0))

    # 1. Trailing NaN suffix matches truncated observed prefix (bias + weight + cov).
    y_suffix = y_full.at[:, t_obs:, :].set(jnp.nan)
    glm_suffix = GLM(conf_full, jrnd.key(0)).initialize(
        t_full, y_suffix, u_full, c_full
    )
    glm_pre = GLM(conf_pre, jrnd.key(0)).initialize(
        t_full[:, :t_obs], y_full[:, :t_obs], u_full[:, :t_obs], c_full[:, :t_obs]
    )
    chex.assert_trees_all_close(
        glm_suffix.readout.weight, glm_pre.readout.weight, atol=1e-5
    )
    if n_steps == 0:
        chex.assert_trees_all_close(
            glm_suffix.readout.layer.bias, glm_pre.readout.layer.bias, atol=1e-5
        )
    else:
        chex.assert_trees_all_close(
            glm_suffix.readout.biases[:t_obs], glm_pre.readout.biases, atol=1e-5
        )
        chex.assert_tree_all_finite(glm_suffix.readout.biases)
    if likelihood == "Gaussian":
        chex.assert_trees_all_close(
            glm_suffix.likelihood.cov(), glm_pre.likelihood.cov(), atol=1e-5
        )

    # 2. Partial NaNs + completely NaN channel stay finite with zero dead-channel loading.
    y_partial = y_full.at[:, :, -1].set(jnp.nan).at[0, 2, 1].set(jnp.nan)
    glm_partial = GLM(conf_full, jrnd.key(0)).initialize(
        t_full, y_partial, u_full, c_full
    )
    chex.assert_tree_all_finite(glm_partial.readout.weight)
    chex.assert_trees_all_close(
        glm_partial.readout.weight[-1], jnp.zeros((latent_dim,)), atol=1e-6
    )
    bias_arr = (
        glm_partial.readout.layer.bias if n_steps == 0 else glm_partial.readout.biases
    )
    chex.assert_tree_all_finite(bias_arr)
