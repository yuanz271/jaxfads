import chex
import equinox as eqx
import pytest
from conftest import make_model_conf, make_sample_data
from jax import Array
from jax import numpy as jnp
from jax import random as jr
from omegaconf import DictConfig

from jaxfads.base import Encoder
from jaxfads.smoother import XFADS


class IdentityEncoder(Encoder):
    """Test encoder: returns first state_dim components of y."""

    def __init__(self, conf: DictConfig, key: Array | None = None):
        del key
        self.conf = conf

    def __call__(self, y: Array, *, key: Array | None = None) -> Array:
        del key
        return y[: int(self.conf.state_dim)]


def test_constructor(tmp_path):
    conf = make_model_conf(
        observation_dim=10,
        state_dim=2,
        mc_size=10,
        dropout=0.5,
        input_dim=1,
        enc_width=16,
        enc_depth=2,
        norm_readout=True,
    )
    model = XFADS(conf, jr.key(0))

    # Verify process noise is model state, not dynamics state.
    assert model.noise is not None
    assert not hasattr(model.dynamics, "noise")

    path = tmp_path / "model.zip"
    XFADS.save(model, path)
    loaded_model = XFADS.load(path)
    assert eqx.tree_equal(model, loaded_model)


def test_noise_init_configured_survives_save_load_roundtrip(tmp_path):
    """Configured Gaussian noise policy and covariance survive save/load/initialize."""
    configured_cov = jnp.asarray([0.25, 0.5, 1.0, 2.0])
    conf = make_model_conf(
        observation_dim=4,
        state_dim=2,
        mc_size=2,
        likelihood="Gaussian",
        obs_cov=configured_cov.tolist(),
        obs_conf={"noise_init": "configured"},
    )
    model = XFADS(conf, jr.key(0))
    path = tmp_path / "configured_noise_model.zip"
    XFADS.save(model, path)
    loaded = XFADS.load(path)

    assert loaded.observation.likelihood.conf.noise_init == "configured"
    chex.assert_trees_all_close(
        loaded.observation.likelihood.cov(), configured_cov, atol=1e-5
    )

    data = make_sample_data(
        n_trials=8,
        n_steps=6,
        observation_dim=4,
        likelihood="Gaussian",
        seed=5,
    )
    # Simulate a trained/loaded checkpoint whose R has drifted from conf.cov.
    loaded = eqx.tree_at(
        lambda m: m.observation.likelihood,
        loaded,
        loaded.observation.likelihood.with_cov(jnp.full((4,), 9.0)),
    )
    reinitialized = loaded.initialize(*data)
    assert reinitialized.observation.likelihood.conf.noise_init == "configured"
    chex.assert_trees_all_close(
        reinitialized.observation.likelihood.cov(), configured_cov, atol=1e-5
    )


def test_scalar_gaussian_cov_save_load_roundtrip(tmp_path):
    """Scalar configured Gaussian cov serializes as a per-channel vector."""
    conf = make_model_conf(
        observation_dim=3,
        state_dim=2,
        mc_size=2,
        likelihood="Gaussian",
        obs_conf={"cov": 0.5, "noise_init": "configured"},
    )
    conf.obs_conf.cov = 0.5
    model = XFADS(conf, jr.key(0))
    chex.assert_shape(model.observation.likelihood.unconstrained_cov, (3,))
    path = tmp_path / "scalar_cov_model.zip"
    XFADS.save(model, path)
    loaded = XFADS.load(path)
    chex.assert_shape(loaded.observation.likelihood.unconstrained_cov, (3,))
    chex.assert_trees_all_close(
        loaded.observation.likelihood.cov(), jnp.full((3,), 0.5), atol=1e-5
    )


def test_top_level_dims_override_subconfig_dims():
    """Top-level state/observation dims must override any sub-config values."""
    y_size, z_size, u_size, n_steps = 5, 3, 2, 7
    conf = make_model_conf(
        observation_dim=y_size,
        state_dim=z_size,
        mc_size=2,
        input_dim=u_size,
        dyn_conf={"state_dim": 999, "observation_dim": 999},
        enc_conf={"observation_dim": 999, "state_dim": 999},
        obs_conf={"observation_dim": 999, "state_dim": 999, "latent_dim": 999},
    )
    model = XFADS(conf, jr.key(0))

    assert int(model.dynamics.conf.state_dim) == z_size
    assert int(model.dynamics.conf.observation_dim) == y_size
    assert int(model.observation.conf.state_dim) == z_size
    assert int(model.observation.conf.latent_dim) == z_size
    assert int(model.observation.conf.observation_dim) == y_size
    assert model.observation.readout.weight.shape == (y_size, z_size)

    data = make_sample_data(
        n_trials=1, n_steps=n_steps, observation_dim=y_size, input_dim=u_size, seed=123
    )
    model = model.initialize(*data)
    free_energy, post_mom, prior_mom = model(*data, key=jr.key(124))
    assert jnp.isfinite(free_energy).all()
    assert jnp.isfinite(post_mom).all()
    assert jnp.isfinite(prior_mom).all()


@pytest.mark.parametrize(
    "mode,approx_kwargs",
    [
        ("smooth", {"rank": 2}),
        ("causal", {}),
    ],
)
def test_mode_smoke_forward_pass(mode, approx_kwargs):
    """XFADS should run end-to-end for each standard inference mode."""
    conf = make_model_conf(
        mode=mode,
        observation_dim=4,
        state_dim=3,
        approx_kwargs=approx_kwargs,
        mc_size=2,
    )
    data = make_sample_data(n_trials=1, n_steps=5, observation_dim=4, seed=1)
    model = XFADS(conf, jr.key(0)).initialize(*data)
    _, post_mom, prior_mom = model(*data, key=jr.key(2))

    assert jnp.isfinite(post_mom).all()
    assert jnp.isfinite(prior_mom).all()


def test_invalid_mode_error_lists_filter_smooth_causal():
    conf = make_model_conf(mode="unknown", observation_dim=2, state_dim=2, mc_size=2)
    data = make_sample_data(n_trials=1, n_steps=3, observation_dim=2, seed=1)
    model = XFADS(conf, jr.key(0)).initialize(*data)

    with pytest.raises(ValueError, match="filter, smooth, causal, nofilt"):
        model(*data, key=jr.key(2))


def test_filter_mode_skips_beta_encoder():
    """mode='filter' does not instantiate or evaluate a beta encoder."""
    conf = make_model_conf(mode="filter", observation_dim=3, state_dim=2, mc_size=2)
    model = XFADS(conf, jr.key(0))
    assert model.beta_encoder is None

    data = make_sample_data(n_trials=1, n_steps=4, observation_dim=3, seed=1)
    model = model.initialize(*data)
    _, post_mom, prior_mom = model(*data, key=jr.key(2))

    assert jnp.isfinite(post_mom).all()
    assert jnp.isfinite(prior_mom).all()


def test_causal_mode_beta_is_strictly_future_with_zero_terminal():
    """In mode='causal', beta[:, -1] == 0 so terminal posterior equals alpha-only filtering."""
    conf_c = make_model_conf(mode="causal", observation_dim=3, state_dim=2, mc_size=2)
    model_c = XFADS(conf_c, jr.key(0))
    data = make_sample_data(n_trials=2, n_steps=5, observation_dim=3, seed=1)
    model_c = model_c.initialize(*data)

    nat_c, mom_c, pred_c = model_c(*data, key=jr.key(2))

    # Build an equivalent filter-mode model sharing the exact alpha_encoder/dynamics/noise/prior
    conf_f = make_model_conf(mode="filter", observation_dim=3, state_dim=2, mc_size=2)
    model_f = XFADS(conf_f, jr.key(0)).initialize(*data)
    nat_f, mom_f, _ = model_f(*data, key=jr.key(2))

    # Terminal step has no future observations => beta[:, -1] == 0 => causal == filter at t = T-1
    chex.assert_trees_all_close(nat_c[:, -1], nat_f[:, -1], atol=1e-5)
    chex.assert_trees_all_close(mom_c[:, -1], mom_f[:, -1], atol=1e-5)
    # Earlier steps incorporate strictly future beta => differ from filter
    assert float(jnp.max(jnp.abs(nat_c[:, :-1] - nat_f[:, :-1]))) > 1e-3
    assert jnp.isfinite(pred_c).all()


@pytest.mark.parametrize("mode", ["smooth", "causal"])
def test_trailing_nan_suffix_matches_truncated_prefix_and_pure_forecast(mode):
    """Trailing NaN observations must zero beta and preserve the observed prefix."""
    t_obs, t_tot = 4, 9
    conf = make_model_conf(mode=mode, observation_dim=3, state_dim=2, mc_size=2)
    t_full, y_full, u_full, c_full = make_sample_data(
        n_trials=2, n_steps=t_tot, observation_dim=3, seed=7
    )
    model = XFADS(conf, jr.key(0)).initialize(t_full, y_full, u_full, c_full)

    y_nan = y_full.at[:, t_obs:, :].set(jnp.nan)
    nat_nan, mom_nan, pred_nan = model(t_full, y_nan, u_full, c_full, key=jr.key(11))
    nat_pre, mom_pre, pred_pre = model(
        t_full[:, :t_obs],
        y_full[:, :t_obs],
        u_full[:, :t_obs],
        c_full[:, :t_obs],
        key=jr.key(11),
    )

    # Observed prefix [0:t_obs] is unaffected by trailing NaN padding
    chex.assert_trees_all_close(nat_nan[:, :t_obs], nat_pre, atol=1e-5)
    chex.assert_trees_all_close(mom_nan[:, :t_obs], mom_pre, atol=1e-5)
    chex.assert_trees_all_close(pred_nan[:, :t_obs], pred_pre, atol=1e-5)

    # Forecast suffix [t_obs:] has alpha = beta = 0 => posterior == predictive
    chex.assert_trees_all_close(mom_nan[:, t_obs:], pred_nan[:, t_obs:], atol=1e-5)

    if mode == "causal":
        conf_f = make_model_conf(
            mode="filter", observation_dim=3, state_dim=2, mc_size=2
        )
        model_f = XFADS(conf_f, jr.key(0)).initialize(t_full, y_full, u_full, c_full)
        nat_f, mom_f, _ = model_f(t_full, y_nan, u_full, c_full, key=jr.key(11))
        # Last observed step t_obs - 1 and entire forecast tail match filter
        chex.assert_trees_all_close(
            nat_nan[:, t_obs - 1 :], nat_f[:, t_obs - 1 :], atol=1e-5
        )
        chex.assert_trees_all_close(
            mom_nan[:, t_obs - 1 :], mom_f[:, t_obs - 1 :], atol=1e-5
        )


@pytest.mark.parametrize("mode", ["smooth", "causal"])
def test_all_nan_observations_match_filter_prior_rollout(mode):
    """All-NaN observations must produce pure prior rollouts with alpha = beta = 0."""
    data = make_sample_data(n_trials=2, n_steps=5, observation_dim=3, seed=9)
    t, y, u, c = data
    y_all_nan = jnp.full_like(y, jnp.nan)

    conf = make_model_conf(mode=mode, observation_dim=3, state_dim=2, mc_size=2)
    conf_f = make_model_conf(mode="filter", observation_dim=3, state_dim=2, mc_size=2)
    model = XFADS(conf, jr.key(0)).initialize(*data)
    model_f = XFADS(conf_f, jr.key(0)).initialize(*data)

    nat, mom, pred = model(t, y_all_nan, u, c, key=jr.key(13))
    nat_f, mom_f, pred_f = model_f(t, y_all_nan, u, c, key=jr.key(13))

    chex.assert_trees_all_close(nat, nat_f, atol=1e-5)
    chex.assert_trees_all_close(mom, mom_f, atol=1e-5)
    chex.assert_trees_all_close(mom, pred, atol=1e-5)
    chex.assert_trees_all_close(pred, pred_f, atol=1e-5)


def test_xfads_nofilt_mode():
    """XFADS should run end-to-end with mode='nofilt' and custom Encoder."""
    conf = make_model_conf(
        mode="nofilt",
        observation_dim=6,
        state_dim=2,
        likelihood="Gaussian",
        obs_cov=1e-3,
        mc_size=2,
        nofilt_eps=1e-6,
        enc_conf={"alpha_encoder": "IdentityEncoder"},
        obs_conf={"readout_init_conf": {"obs_noise_var": 0.0}},
    )
    model = XFADS(conf, jr.key(0))
    assert model.beta_encoder is None

    data = make_sample_data(
        n_trials=1, n_steps=5, observation_dim=6, likelihood="Gaussian", seed=1
    )
    model = model.initialize(*data)
    nature, post_mom, prior_mom = model(*data, key=jr.key(2))

    assert jnp.isfinite(nature).all()
    assert jnp.isfinite(post_mom).all()
    assert jnp.isfinite(prior_mom).all()
