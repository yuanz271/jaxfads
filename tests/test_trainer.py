import chex
import equinox as eqx
import jax
import numpy as np
import optax
import pytest
from conftest import device_batch_size, make_model_conf, make_sample_data
from jax import numpy as jnp
from jax import random as jrnd
from omegaconf import OmegaConf

from jaxfads import XFADS
from jaxfads.training import (
    GaussianObservationMstep,
    MVNNoiseMstep,
    batch_loss,
    register_model_transformation,
    train,
)
from jaxfads.training.msteps import gaussian_observation_stat
from jaxfads.training.trainer import batch_elbo
from jaxfads.training.transforms import (
    _MODEL_TRANSFORMATIONS,
    build_model_transformation,
)


@pytest.fixture
def trainer_config():
    """Default fast training configuration safe for any device count."""
    return OmegaConf.create({
        "max_epoch": 2,
        "learning_rate": 1e-3,
        "batch_size": device_batch_size(4),
        "seed": 42,
        "model_transformations": [],
    })


@pytest.fixture
def sample_data():
    """Poisson-observation training data."""
    n_trials = 2 * device_batch_size(4)
    return make_sample_data(
        n_trials=n_trials,
        n_steps=6,
        observation_dim=6,
        input_dim=1,
        likelihood="Poisson",
        seed=42,
    )


@pytest.fixture
def model_conf():
    """Minimal Poisson-likelihood XFADS config."""
    return make_model_conf(
        observation_dim=6, state_dim=2, input_dim=1, likelihood="Poisson"
    )


@pytest.fixture
def gaussian_model_conf():
    """Minimal Gaussian-likelihood XFADS config for M-step tests."""
    return make_model_conf(
        observation_dim=6,
        state_dim=2,
        input_dim=1,
        likelihood="Gaussian",
        obs_cov=1e-4,
    )


@pytest.fixture
def gaussian_sample_data():
    """Gaussian-observation training data."""
    n_trials = 2 * device_batch_size(4)
    return make_sample_data(
        n_trials=n_trials,
        n_steps=6,
        observation_dim=6,
        input_dim=1,
        likelihood="Gaussian",
        seed=7,
    )


@pytest.mark.parametrize("cov_value", [0.5, [0.5]])
def test_broadcast_gaussian_cov_shape_consistent_during_training(cov_value):
    """Scalar/singleton cov stays per-channel through init and M-step training."""
    obs_dim = 3
    conf = make_model_conf(
        observation_dim=obs_dim,
        state_dim=2,
        likelihood="Gaussian",
        obs_cov=0.5,
        obs_conf={"noise_init": "configured"},
        mc_size=2,
    )
    conf.obs_conf.cov = cov_value
    data = make_sample_data(
        n_trials=device_batch_size(2),
        n_steps=4,
        observation_dim=obs_dim,
        likelihood="Gaussian",
        seed=3,
    )
    model = XFADS(conf, jrnd.key(0))
    chex.assert_shape(model.observation.likelihood.unconstrained_cov, (obs_dim,))
    chex.assert_trees_all_close(
        model.observation.likelihood.cov(), jnp.full((obs_dim,), 0.5), atol=1e-5
    )
    model = model.initialize(*data)
    chex.assert_shape(model.observation.likelihood.unconstrained_cov, (obs_dim,))
    chex.assert_trees_all_close(
        model.observation.likelihood.cov(), jnp.full((obs_dim,), 0.5), atol=1e-5
    )
    trainer_conf = OmegaConf.create({
        "max_epoch": 1,
        "learning_rate": 1e-3,
        "batch_size": device_batch_size(2),
        "seed": 0,
        "model_transformations": [{"name": "gaussian_observation"}],
    })
    trained = train(model, data, conf=trainer_conf)
    chex.assert_shape(trained.observation.likelihood.unconstrained_cov, (obs_dim,))
    chex.assert_shape(trained.observation.likelihood.cov(), (obs_dim,))


def test_q_config_initialization_precedes_optimizer_init(
    gaussian_model_conf, trainer_config, gaussian_sample_data
):
    """The optimizer receives Q initialized from serializable trainer config."""
    model = XFADS(gaussian_model_conf, jrnd.key(0)).initialize(*gaussian_sample_data)
    expected_free = model.approx.free_from_kw(scale=0.25)
    trainer_config.model_transformations = [
        {"name": "mvn_noise", "q_scale": 0.25, "q_prior_fraction": 0.1}
    ]
    trainer_config.max_epoch = 1
    seen = []

    def init_fn(params):
        seen.append(params.noise)
        return ()

    def update_fn(updates, state, params=None):
        del params
        return updates, state

    train(
        model,
        gaussian_sample_data,
        conf=trainer_config,
        optimizer=optax.GradientTransformation(init_fn, update_fn),
    )

    assert len(seen) == 1
    chex.assert_trees_all_close(seen[0], expected_free)


def test_train_with_configured_model_transformations(
    gaussian_model_conf, trainer_config, gaussian_sample_data
):
    """Configured R/Q transforms run after one optimizer forward pass."""
    trainer_config.model_transformations = [
        {"name": "gaussian_observation"},
        {"name": "mvn_noise", "q_scale": 1.0, "q_prior_fraction": 0.1},
    ]
    trainer_config.max_epoch = 1
    model = XFADS(gaussian_model_conf, jrnd.key(0)).initialize(*gaussian_sample_data)
    trained = train(model, gaussian_sample_data, conf=trainer_config)
    assert jnp.isfinite(trained.observation.likelihood.cov()).all()
    assert jnp.isfinite(trained.noise).all()


def test_mvn_noise_mstep_unchanged_by_zero_site_mc_causal():
    """Zero-site causal Monte Carlo must not induce spurious KL or Q drift."""
    from jaxfads import core

    d, T, mc_size = 3, 5, 16
    conf = make_model_conf(
        state_dim=d,
        observation_dim=4,
        dynamics="Identity",
        integrator="Identity",
        approx_kwargs={"rank": d, "use_sigma_points": False},
        likelihood="Gaussian",
        mc_size=mc_size,
    )
    model = XFADS(conf, jrnd.key(0))
    q = 0.05 * jnp.eye(d)
    model = eqx.tree_at(lambda m: m.noise, model, model.approx.cov_to_free(q))
    approx = model.approx
    alpha = jnp.zeros((T, approx.param_size()))
    beta = jnp.zeros_like(alpha)
    u = jnp.zeros((T, 0))
    c = jnp.zeros((T, 0))

    nature, moment, moment_p = core.causal(
        model, jrnd.key(1), jnp.arange(T), alpha, beta, u, c
    )
    kl = jax.vmap(approx.kl)(moment, moment_p)
    assert float(jnp.max(kl)) < 1e-6

    updated = MVNNoiseMstep(q_scale=0.05, q_prior_fraction=0.0)(
        model,
        (None, None, None, None),
        (nature[None], moment[None], moment_p[None]),
        key=jrnd.key(2),
    )
    q_new = updated.approx.free_to_cov(updated.noise)
    chex.assert_trees_all_close(q_new, q, atol=5e-5)


@pytest.mark.parametrize("rank", [0, 2])
def test_mvn_noise_mstep_t1_preserves_model_noise(gaussian_model_conf, rank):
    """Direct M-step leaves model.noise untouched for T == 1."""
    d = 2
    gaussian_model_conf.state_dim = d
    gaussian_model_conf.approx_kwargs = {"rank": rank}
    plugin = MVNNoiseMstep(q_scale=0.25, q_prior_fraction=0.0)
    model = plugin.initialize(XFADS(gaussian_model_conf, jrnd.key(0)), key=jrnd.key(1))
    data = make_sample_data(
        n_trials=4, n_steps=1, observation_dim=6, likelihood="Gaussian", seed=11
    )
    forward = model(*data, key=jrnd.key(2))
    assert forward[1].shape[1] == 1

    updated = plugin(model, data, forward, key=jrnd.key(3))
    chex.assert_trees_all_close(updated.noise, model.noise, atol=0.0, rtol=0.0)
    chex.assert_tree_all_finite(updated.noise)


@pytest.mark.parametrize("rank", [0, 2])
def test_train_mvn_noise_mstep_t1_preserves_initialized_q(gaussian_model_conf, rank):
    """train() with the mvn_noise transform preserves Q at T == 1 (no NaNs)."""
    d = 2
    gaussian_model_conf.state_dim = d
    gaussian_model_conf.approx_kwargs = {"rank": rank}
    gaussian_model_conf.mc_size = 2
    batch = device_batch_size(2)
    data = make_sample_data(
        n_trials=2 * batch,
        n_steps=1,
        observation_dim=6,
        likelihood="Gaussian",
        seed=13,
    )
    model = XFADS(gaussian_model_conf, jrnd.key(0))
    trainer_conf = OmegaConf.create({
        "max_epoch": 1,
        "learning_rate": 1e-3,
        "batch_size": batch,
        "seed": 0,
        "model_transformations": [
            {"name": "gaussian_observation"},
            {"name": "mvn_noise", "q_scale": 0.25, "q_prior_fraction": 0.0},
        ],
    })
    trained = train(model, data, conf=trainer_conf)
    expected_noise = model.approx.free_from_kw(scale=0.25)
    chex.assert_trees_all_close(trained.noise, expected_noise, atol=1e-6, rtol=1e-6)
    q = trained.approx.free_to_cov(trained.noise)
    chex.assert_tree_all_finite(q)
    chex.assert_trees_all_close(q, 0.25 * jnp.eye(d), atol=1e-5, rtol=1e-5)


def test_mvn_noise_mstep_initializes_isotropic_q(gaussian_model_conf):
    """q_scale initializes Q to q_scale times identity."""
    gaussian_model_conf.state_dim = 3
    model = XFADS(gaussian_model_conf, jrnd.key(0))
    model = MVNNoiseMstep(q_scale=0.25).initialize(model, key=jrnd.key(1))
    approx = model.approx
    _mean, q = approx.unpack(approx.canon_to_moment(approx.free_to_canon(model.noise)))
    chex.assert_trees_all_close(q, 0.25 * jnp.eye(3), atol=1e-5)


@pytest.mark.parametrize("rank", [0, 3])
def test_mvn_noise_mstep_matches_fractional_q_prior(gaussian_model_conf, rank):
    """The Q update uses the plugin's initializer and fractional prior center."""
    d = 3
    gaussian_model_conf.state_dim = d
    gaussian_model_conf.approx_kwargs = {"rank": rank}
    plugin = MVNNoiseMstep(q_scale=0.25, q_prior_fraction=0.5)
    model = plugin.initialize(XFADS(gaussian_model_conf, jrnd.key(0)), key=jrnd.key(1))
    approx = model.approx
    mean_t = jnp.array([1.0, -2.0, 0.5])
    mean_f = jnp.zeros(d)
    cov_t = jnp.diag(jnp.array([0.2, 0.3, 0.4]))
    cov_f = jnp.diag(jnp.array([0.4, 0.5, 0.6]))
    _mean_q, q = approx.unpack(
        approx.canon_to_moment(approx.free_to_canon(model.noise))
    )
    posterior = jnp.stack((
        approx.pack(jnp.zeros(d), cov_t),
        approx.pack(mean_t, cov_t),
    ))[None]
    predictive = jnp.stack((
        approx.pack(jnp.zeros(d), cov_f + q),
        approx.pack(mean_f, cov_f + q),
    ))[None]

    updated = plugin(
        model,
        (None, None, None, None),
        (jnp.zeros_like(posterior), posterior, predictive),
        key=jrnd.key(2),
    )
    _mean, q_updated = approx.unpack(
        approx.canon_to_moment(approx.free_to_canon(updated.noise))
    )
    cov_pred = cov_f + q
    k_q = q @ jnp.linalg.inv(cov_pred)
    e_tilde = k_q @ (mean_t - mean_f)
    q_hat = jnp.outer(e_tilde, e_tilde) + k_q @ cov_t @ k_q.T + (q - k_q @ q)
    expected = (q_hat + 0.5 * 0.25 * jnp.eye(d)) / 1.5
    if rank == 0:
        expected = jnp.diag(jnp.diagonal(expected))
    chex.assert_trees_all_close(q_updated, expected, atol=1e-5)


@pytest.mark.parametrize("rank", [0, 3])
def test_mvn_noise_mstep_exact_em_fixed_point_and_kl_monotonicity(
    gaussian_model_conf, rank
):
    """Exact EM leaves Q invariant at balanced residuals and monotonically lowers KL."""
    d = 3
    gaussian_model_conf.state_dim = d
    gaussian_model_conf.approx_kwargs = {"rank": rank}
    q_true = 1e-3 * jnp.eye(d)
    model = MVNNoiseMstep(q_scale=1e-3, q_prior_fraction=0.0).initialize(
        XFADS(gaussian_model_conf, jrnd.key(0)), key=jrnd.key(1)
    )
    approx = model.approx

    # 1. Fixed point with P_f >> Q: E[r r^T] = P_pred - P_t => Q_new == Q
    cov_f = 0.5 * jnp.eye(d)
    cov_t = 0.05 * jnp.eye(d)
    cov_pred = cov_f + q_true
    # Construct 2*d symmetric residual samples with mean outer product == cov_pred - cov_t
    delta_diag = jnp.sqrt(jnp.diagonal(cov_pred - cov_t))
    residuals = jnp.concatenate(
        [jnp.diag(delta_diag) * jnp.sqrt(d), -jnp.diag(delta_diag) * jnp.sqrt(d)],
        axis=0,
    )  # (2d, d)
    zeros = jnp.zeros((2 * d, d))
    pack_b = jax.vmap(approx.pack, in_axes=(0, None))
    posterior = jnp.stack([pack_b(zeros, cov_t), pack_b(residuals, cov_t)], axis=1)
    predictive = jnp.stack([pack_b(zeros, cov_pred), pack_b(zeros, cov_pred)], axis=1)

    plugin = MVNNoiseMstep(q_scale=1e-3, q_prior_fraction=0.0)
    updated = plugin(
        model,
        (None, None, None, None),
        (jnp.zeros_like(posterior), posterior, predictive),
        key=jrnd.key(2),
    )
    _, q_updated = approx.unpack(
        approx.canon_to_moment(approx.free_to_canon(updated.noise))
    )
    chex.assert_trees_all_close(q_updated, q_true, rtol=1e-3, atol=1e-6)

    # 2. Strict KL monotonicity across miscalibrated Q_old (with non-diagonal covs for full)
    if rank == 0:
        p_t = jnp.diag(jnp.array([0.04, 0.08, 0.12]))
        p_f = jnp.diag(jnp.array([0.2, 0.3, 0.4]))
    else:
        a = jnp.array([[0.3, 0.1, -0.05], [0.0, 0.4, 0.15], [0.0, 0.0, 0.35]])
        b = jnp.array([[0.5, -0.1, 0.2], [0.0, 0.6, -0.1], [0.0, 0.0, 0.45]])
        p_t = a @ a.T
        p_f = b @ b.T
    r_samples = jrnd.normal(jrnd.key(3), (16, d)) * 0.2
    zeros_16 = jnp.zeros((16, d))
    post_m = jnp.stack([pack_b(zeros_16, p_t), pack_b(r_samples, p_t)], axis=1)

    def _mean_kl(q_mat):
        pred_m = pack_b(zeros_16, p_f + q_mat)
        return float(jnp.mean(jax.vmap(approx.kl)(post_m[:, 1], pred_m)))

    for mult in (0.1, 1.0, 10.0, 100.0):
        q_old = (mult * 1e-2) * jnp.eye(d)
        m_old = eqx.tree_at(lambda m: m.noise, model, approx.cov_to_free(q_old))
        pred_old = jnp.stack(
            [pack_b(zeros_16, p_f + q_old), pack_b(zeros_16, p_f + q_old)], axis=1
        )
        m_new = plugin(
            m_old,
            (None, None, None, None),
            (jnp.zeros_like(post_m), post_m, pred_old),
            key=jrnd.key(4),
        )
        _, q_new = approx.unpack(
            approx.canon_to_moment(approx.free_to_canon(m_new.noise))
        )
        assert _mean_kl(q_new) <= _mean_kl(q_old) + 1e-6


@pytest.mark.parametrize("rank", [0, 3])
def test_mvn_noise_mstep_stable_under_float32_unpack_cancellation(
    gaussian_model_conf, rank
):
    """Exact EM must stay PSD and bounded when large means cause float32 unpack cancellation."""
    d = 3
    gaussian_model_conf.state_dim = d
    gaussian_model_conf.approx_kwargs = {"rank": rank}
    q_init = 1e-3 * jnp.eye(d, dtype=jnp.float32)
    model = MVNNoiseMstep(q_scale=1e-3, q_prior_fraction=0.0).initialize(
        XFADS(gaussian_model_conf, jrnd.key(0)), key=jrnd.key(1)
    )
    approx = model.approx

    # Large mean causes MVN.unpack(pack(m, Q)) to lose Q in float32 (P_pred < Q).
    m = jnp.full((d,), 300.0, dtype=jnp.float32)
    r = jnp.full((d,), 0.01, dtype=jnp.float32)
    p_t = 1e-3 * jnp.eye(d, dtype=jnp.float32)
    pred_mom = approx.pack(m, q_init)
    post_mom = approx.pack(m + r, p_t)
    predictive = jnp.stack([pred_mom, pred_mom])[None]
    posterior = jnp.stack([post_mom, post_mom])[None]

    updated = MVNNoiseMstep(q_scale=1e-3, q_prior_fraction=0.0)(
        model,
        (None, None, None, None),
        (jnp.zeros_like(posterior), posterior, predictive),
        key=jrnd.key(2),
    )
    q_new = approx.free_to_cov(updated.noise)
    chex.assert_tree_all_finite(q_new)
    assert float(jnp.min(jnp.linalg.eigvalsh(q_new))) > 0.0
    # True Q_hat = r r^T + P_t (O(1e-3)), must not explode from k_q > 1
    assert float(jnp.max(jnp.abs(q_new))) < 5e-3


@pytest.mark.parametrize("q_scale", [0.0, -1.0, float("nan"), float("inf")])
def test_mvn_noise_mstep_q_scale_must_be_positive_and_finite(q_scale):
    """q_scale is a scalar process variance, not an arbitrary scale."""
    with pytest.raises(ValueError, match="finite and positive"):
        MVNNoiseMstep(q_scale=q_scale)


@pytest.mark.parametrize("update_rate", [0.0, -0.1, 1.1, float("nan"), float("inf")])
def test_transform_update_rate_must_be_in_unit_interval(update_rate):
    with pytest.raises(ValueError, match=r"in \(0, 1\]"):
        MVNNoiseMstep(update_rate=update_rate)
    with pytest.raises(ValueError, match=r"in \(0, 1\]"):
        GaussianObservationMstep(update_rate=update_rate)


def test_gaussian_observation_mstep_ema_averages_variance_space(
    gaussian_model_conf, gaussian_sample_data
):
    model = XFADS(gaussian_model_conf, jrnd.key(0)).initialize(*gaussian_sample_data)
    forward = model(*gaussian_sample_data, key=jrnd.key(1))
    current = model.observation.likelihood.cov()
    direct = GaussianObservationMstep()(
        model, gaussian_sample_data, forward, key=jrnd.key(2)
    )
    target = direct.observation.likelihood.cov()
    averaged = GaussianObservationMstep(update_rate=0.25)(
        model, gaussian_sample_data, forward, key=jrnd.key(2)
    )
    expected = 0.75 * current + 0.25 * target
    chex.assert_trees_all_close(
        averaged.observation.likelihood.cov(), expected, atol=1e-5
    )


def test_gaussian_observation_mstep_preserves_cov_on_all_nan_channel(
    gaussian_model_conf, gaussian_sample_data
):
    model = XFADS(gaussian_model_conf, jrnd.key(0)).initialize(*gaussian_sample_data)
    t, y, u, c = gaussian_sample_data
    y_missing = y.at[:, :, 0].set(jnp.nan)
    forward = model(t, y_missing, u, c, key=jrnd.key(1))
    current = model.observation.likelihood.cov()
    updated = GaussianObservationMstep(update_rate=1.0)(
        model, (t, y_missing, u, c), forward, key=jrnd.key(2)
    )
    chex.assert_trees_all_close(
        updated.observation.likelihood.cov()[0], current[0], atol=1e-6
    )


@pytest.mark.parametrize("rank", [0, 2])
def test_mvn_noise_mstep_ema_averages_covariance_space(gaussian_model_conf, rank):
    d = 2
    gaussian_model_conf.state_dim = d
    gaussian_model_conf.approx_kwargs = {"rank": rank}
    model = MVNNoiseMstep(q_scale=1.0, update_rate=0.25).initialize(
        XFADS(gaussian_model_conf, jrnd.key(0)), key=jrnd.key(1)
    )
    approx = model.approx
    current = jnp.eye(d)
    posterior = jnp.stack((
        approx.pack(jnp.zeros(d), current),
        approx.pack(jnp.zeros(d), current),
    ))[None]
    predictive = jnp.stack((
        approx.pack(jnp.zeros(d), 2.0 * current),
        approx.pack(jnp.zeros(d), 2.0 * current),
    ))[None]
    direct = MVNNoiseMstep(q_scale=1.0, q_prior_fraction=0.0, update_rate=1.0)(
        model,
        (None, None, None, None),
        (jnp.zeros_like(posterior), posterior, predictive),
        key=jrnd.key(2),
    )
    _, target = approx.unpack(
        approx.canon_to_moment(approx.free_to_canon(direct.noise))
    )
    updated = MVNNoiseMstep(q_scale=1.0, q_prior_fraction=0.0, update_rate=0.25)(
        model,
        (None, None, None, None),
        (jnp.zeros_like(posterior), posterior, predictive),
        key=jrnd.key(2),
    )
    _, q = approx.unpack(approx.canon_to_moment(approx.free_to_canon(updated.noise)))
    expected = 0.75 * current + 0.25 * target
    chex.assert_trees_all_close(q, expected, atol=1e-5)


def test_transform_config_rejects_unknown_name(trainer_config, model_conf, sample_data):
    trainer_config.model_transformations = [{"name": "unknown"}]
    with pytest.raises(ValueError, match="Unknown model_transformation"):
        train(XFADS(model_conf, jrnd.key(0)), sample_data, conf=trainer_config)


def test_transform_does_not_run_model_forward(
    gaussian_model_conf, gaussian_sample_data, monkeypatch
):
    model = XFADS(gaussian_model_conf, jrnd.key(0)).initialize(*gaussian_sample_data)
    calls = []
    original = XFADS.__call__

    def counted(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(XFADS, "__call__", counted)
    forward = model(*gaussian_sample_data, key=jrnd.key(1))
    GaussianObservationMstep(update_rate=0.25)(
        model, gaussian_sample_data, forward, key=jrnd.key(2)
    )
    assert len(calls) == 1


def test_train_accepts_user_optimizer(model_conf, trainer_config, sample_data):
    """A user-supplied optax optimizer is used in place of the default."""
    default = train(
        XFADS(model_conf, jrnd.key(0)), sample_data, conf=trainer_config, optimizer=None
    )
    custom = train(
        XFADS(model_conf, jrnd.key(0)),
        sample_data,
        conf=trainer_config,
        optimizer=optax.sgd(1e-2),
    )
    assert jnp.any(default.noise != custom.noise)


@pytest.mark.parametrize("opt_name", ["prodigy", "adamw"])
def test_train_with_params_aware_optimizer(
    model_conf, trainer_config, sample_data, opt_name
):
    """Params-aware optimizers (reading current params at update) work via train()."""
    steps = trainer_config.max_epoch * 2
    optimizers = {
        "prodigy": optax.contrib.prodigy(
            learning_rate=optax.linear_schedule(1.0, 0.0, steps)
        ),
        "adamw": optax.adamw(1e-3, weight_decay=1e-2),
    }

    model = XFADS(model_conf, jrnd.key(0))
    before = np.asarray(model.noise)
    trained = train(
        model, sample_data, conf=trainer_config, optimizer=optimizers[opt_name]
    )

    assert jnp.all(jnp.isfinite(trained.noise))
    assert np.any(np.asarray(trained.noise) != before)


@pytest.mark.parametrize("optimizer", [None, optax.sgd(1e-1)], ids=["default", "sgd"])
def test_train_freeze_paths_keeps_selected_leaves_fixed(
    model_conf, trainer_config, sample_data, optimizer
):
    """freeze_paths freezes multiple leaves with both default and custom optimizers."""
    trainer_config.freeze_paths = ["noise", "unconstrained_prior_natural"]
    model = XFADS(model_conf, jrnd.key(0))
    noise0 = np.asarray(model.noise)
    prior0 = np.asarray(model.unconstrained_prior_natural)

    trained = train(model, sample_data, conf=trainer_config, optimizer=optimizer)
    np.testing.assert_allclose(np.asarray(trained.noise), noise0, atol=0.0)
    np.testing.assert_allclose(
        np.asarray(trained.unconstrained_prior_natural), prior0, atol=0.0
    )


@pytest.mark.parametrize(
    "freeze_paths,transformation",
    [
        (["noise"], {"name": "mvn_noise", "q_scale": 0.25}),
        (["noise.subleaf"], {"name": "mvn_noise", "q_scale": 0.25}),
        (["observation"], {"name": "gaussian_observation"}),
        (["observation.likelihood"], {"name": "gaussian_observation"}),
    ],
)
def test_train_rejects_transform_frozen_path_overlapping_freeze_paths(
    gaussian_model_conf,
    trainer_config,
    gaussian_sample_data,
    freeze_paths,
    transformation,
):
    """Exact or dot-prefix overlap between freeze_paths and a transform raises."""
    trainer_config.freeze_paths = freeze_paths
    trainer_config.model_transformations = [transformation]
    model = XFADS(gaussian_model_conf, jrnd.key(0))
    with pytest.raises(ValueError, match="conflicts with freeze_paths"):
        train(model, gaussian_sample_data, conf=trainer_config)


def test_train_rejects_overlapping_transform_frozen_paths(
    gaussian_model_conf,
    trainer_config,
    gaussian_sample_data,
):
    """Two active transforms claiming overlapping frozen paths raise ValueError."""
    trainer_config.model_transformations = [
        {"name": "mvn_noise", "q_scale": 0.25},
    ]
    model = XFADS(gaussian_model_conf, jrnd.key(0))
    with pytest.raises(ValueError, match="conflicts with another transform"):
        train(
            model,
            gaussian_sample_data,
            conf=trainer_config,
            model_transformations=(MVNNoiseMstep(q_scale=0.1),),
        )


def test_train_splits_distinct_keys_for_forward_and_transforms(
    gaussian_model_conf,
    trainer_config,
    gaussian_sample_data,
    monkeypatch,
):
    """Forward pass and transforms receive independent PRNG keys at init and step."""
    init_keys: list[jax.Array] = []
    step_keys: list[jax.Array] = []
    forward_keys: list[jax.Array] = []

    orig_call = XFADS.__call__

    def _capture_forward(self, *args, key, **kwargs):
        jax.debug.callback(lambda k: forward_keys.append(k), jrnd.key_data(key))
        return orig_call(self, *args, key=key, **kwargs)

    monkeypatch.setattr(XFADS, "__call__", _capture_forward)

    class _KeyRecorder:
        def initialize(self, model, *, key):
            init_keys.append(jrnd.key_data(key))
            return model

        def __call__(self, model, batch, forward, *, key):
            del batch, forward
            jax.debug.callback(lambda k: step_keys.append(k), jrnd.key_data(key))
            return model

        def frozen_paths(self, model):
            del model
            return []

    model = XFADS(gaussian_model_conf, jrnd.key(0))
    trainer_config.max_epoch = 1
    trainer_config.model_transformations = []
    train(
        model,
        gaussian_sample_data,
        conf=trainer_config,
        model_transformations=(_KeyRecorder(), _KeyRecorder()),
    )

    assert len(init_keys) == 2
    assert not jnp.array_equal(init_keys[0], init_keys[1])
    assert len(forward_keys) >= 1 and len(step_keys) == 2 * len(forward_keys)
    # Within each step, the two transform keys must differ from each other and forward.
    for i, fk in enumerate(forward_keys):
        tk0, tk1 = step_keys[2 * i], step_keys[2 * i + 1]
        assert not jnp.array_equal(tk0, tk1)
        assert not jnp.array_equal(tk0, fk)
        assert not jnp.array_equal(tk1, fk)


def test_train_freeze_paths_overlapping_model_frozen_paths_succeeds(
    trainer_config,
):
    """Overlap between conf.freeze_paths and model.frozen_paths() is allowed."""
    state_dim, obs_dim = 1, 3
    conf = make_model_conf(
        state_dim=state_dim,
        observation_dim=obs_dim,
        dynamics="HidaMatern",
        integrator="Identity",
        likelihood="Gaussian",
        obs_cov=0.5,
        readout_init=None,
        mc_size=2,
        dyn_conf={
            "dt": 0.04,
            "kernels": [{"sigma": 1.0, "rho": 0.5, "omega": 0.0, "order": 0}],
        },
        enc_conf={"dropout": None},
    )
    model = XFADS(conf, jrnd.key(0))
    assert "noise" in model.frozen_paths()
    batch = device_batch_size(2)
    data = make_sample_data(
        n_trials=2 * batch,
        n_steps=4,
        observation_dim=obs_dim,
        likelihood="Gaussian",
        seed=19,
    )
    trainer_config.batch_size = batch
    trainer_config.freeze_paths = ["noise"]
    noise_before = jnp.copy(model.noise)

    trained = train(model, data, conf=trainer_config)
    chex.assert_trees_all_close(trained.noise, noise_before, atol=0.0, rtol=0.0)
    chex.assert_tree_all_finite(batch_loss(trained, data, jrnd.key(20)))


def test_train_freeze_paths_invalid_path_raises(
    model_conf, trainer_config, sample_data
):
    model = XFADS(model_conf, jrnd.key(0))
    trainer_config.max_epoch = 1
    trainer_config.freeze_paths = ["does.not.exist"]

    with pytest.raises(ValueError, match="Invalid freeze path"):
        train(model, sample_data, conf=trainer_config)


def test_train_lora_rank1_end_to_end(model_conf, trainer_config, sample_data):
    """MVN rank-1 trains and runs end-to-end without NaNs."""
    model_conf.approx_kwargs = {"rank": 1}
    model_conf.mc_size = 2
    model = XFADS(model_conf, jrnd.key(0))

    trained_model = train(model, sample_data, conf=trainer_config)
    batch = tuple(x[:2] for x in sample_data)
    free_energy, post_mom, prior_mom = trained_model(*batch, key=jrnd.key(1))

    assert jnp.isfinite(free_energy).all()
    assert jnp.isfinite(post_mom).all()
    assert jnp.isfinite(prior_mom).all()


def test_batch_loss_remains_scalar(gaussian_model_conf, gaussian_sample_data):
    """The public batch_loss API remains a pure scalar objective."""
    model = XFADS(gaussian_model_conf, jrnd.key(0))
    loss = batch_loss(model, gaussian_sample_data, jrnd.key(1))
    assert loss.shape == ()


def test_gaussian_observation_stat_matches_dense_diag(
    gaussian_model_conf, gaussian_sample_data
):
    model = XFADS(gaussian_model_conf, jrnd.key(0))
    t, y, u, c = gaussian_sample_data
    _, moment, _ = model(t, y, u, c, key=jrnd.key(1))
    mean_z, cov_z = model.latent_moments(moment)
    stat = gaussian_observation_stat(t, y, mean_z, cov_z, model.observation.readout)

    mean_y = jax.vmap(jax.vmap(model.observation.readout))(t, mean_z)
    C = model.observation.readout.weight
    with jax.default_matmul_precision("highest"):
        dense_var = jax.vmap(jax.vmap(lambda cov: jnp.diag(C @ cov @ C.T)))(cov_z)
    expected = (y - mean_y) ** 2 + dense_var
    chex.assert_trees_all_close(stat, expected, rtol=1e-5, atol=1e-5)


def test_gaussian_observation_stat_matches_gaussian_eloglik_moments(
    gaussian_model_conf, gaussian_sample_data
):
    """Per-entry expected squared residual reproduces Gaussian.eloglik_moments."""
    model = XFADS(gaussian_model_conf, jrnd.key(0))
    t, y, u, c = gaussian_sample_data
    _, moment, _ = model(t, y, u, c, key=jrnd.key(1))
    mean_f, cov_f = model.latent_moments(moment)
    y_missing = y.at[0, 1, 2].set(jnp.nan)

    readout = model.observation.readout
    stat = gaussian_observation_stat(t, y_missing, mean_f, cov_f, readout)
    r = model.observation.likelihood.cov()
    valid = jnp.isfinite(y_missing)
    from_stat = jnp.sum(
        jnp.where(valid, -0.5 * (jnp.log(2.0 * jnp.pi * r) + stat / r), 0.0)
    )
    eloglik = jax.vmap(
        jax.vmap(
            lambda ti, yi, mi, ci: model.observation.eloglik_moments(ti, mi, ci, yi)
        )
    )(t, y_missing, mean_f, cov_f)
    chex.assert_trees_all_close(from_stat, jnp.sum(eloglik), rtol=1e-5, atol=1e-5)


def test_batch_elbo_accepts_1d_times(gaussian_model_conf, gaussian_sample_data):
    """batch_elbo broadcasts 1D (T,) times to match (N, T) when N != T."""
    model = XFADS(gaussian_model_conf, jrnd.key(0))
    t_2d, y, u, c = gaussian_sample_data
    t_1d = t_2d[0]
    _, moment, moment_p = model(t_2d, y, u, c, key=jrnd.key(1))
    elbo_key = jrnd.key(2)
    elbo_1d = batch_elbo(model, elbo_key, t_1d, moment, moment_p, y, beta=0.8)
    elbo_2d = batch_elbo(model, elbo_key, t_2d, moment, moment_p, y, beta=0.8)
    chex.assert_trees_all_close(elbo_1d, elbo_2d, rtol=1e-6, atol=1e-6)


def test_train_applies_regularizer(model_conf, trainer_config, sample_data):
    """A regularizer passed to ``train`` is wired into the optimized loss."""

    def strong_reg(m):
        return 1e2 * jnp.sum(m.noise**2)

    def fresh_model():
        return XFADS(model_conf, jrnd.key(0)).initialize(*sample_data)

    base = train(fresh_model(), sample_data, conf=trainer_config)
    reg = train(fresh_model(), sample_data, conf=trainer_config, regularizer=strong_reg)
    assert jnp.any(base.noise != reg.noise)


def test_train_with_param_schedule_anneals_noise(
    model_conf, trainer_config, sample_data
):
    """``train(..., param_schedule=...)`` drives noise on schedule when frozen."""
    model = XFADS(model_conf, jrnd.key(0)).initialize(*sample_data)
    approx = model.approx
    total_steps = trainer_config.max_epoch * (
        sample_data[0].shape[0] // trainer_config.batch_size
    )
    decay = optax.exponential_decay(2.0, total_steps - 1, 0.01 / 2.0, end_value=0.01)

    def schedule(m, step):
        return eqx.tree_at(lambda x: x.noise, m, approx.free_from_kw(scale=decay(step)))

    trainer_config.freeze_paths = ["noise"]
    trained = train(model, sample_data, conf=trainer_config, param_schedule=schedule)

    expected_final = approx.free_from_kw(scale=0.01)
    assert jnp.allclose(trained.noise, expected_final, atol=1e-5)


def test_param_schedule_without_freeze_paths_gets_fought_by_optimizer(
    model_conf, trainer_config, sample_data
):
    """Without ``freeze_paths``, optimizer updates perturb scheduled ``noise``."""
    model = XFADS(model_conf, jrnd.key(0)).initialize(*sample_data)
    approx = model.approx

    def schedule(m, step):
        del step
        return eqx.tree_at(lambda x: x.noise, m, approx.free_from_kw(scale=1.0))

    trainer_config.freeze_paths = []
    trained = train(model, sample_data, conf=trainer_config, param_schedule=schedule)
    expected = approx.free_from_kw(scale=1.0)
    assert not jnp.allclose(trained.noise, expected, atol=1e-5)


def test_register_model_transformation_resolves_from_config(monkeypatch):
    """Custom model transformations registered by name build cleanly from config."""
    monkeypatch.setitem(_MODEL_TRANSFORMATIONS, "_dummy_tx", None)
    monkeypatch.delitem(_MODEL_TRANSFORMATIONS, "_dummy_tx")

    @register_model_transformation("_dummy_tx")
    class _DummyTx:
        def __init__(self, scale: float = 1.0):
            self.scale = scale

        def initialize(self, model, *, key):
            del key
            return model

        def __call__(self, model, batch, forward, *, key):
            del batch, forward, key
            return model

        def frozen_paths(self, model) -> list[str]:
            del model
            return []

    tx = build_model_transformation({"name": "_dummy_tx", "scale": 2.5})
    assert isinstance(tx, _DummyTx)
    assert tx.scale == 2.5
