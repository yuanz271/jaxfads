"""Discriminative tests for fixed Hida–Matérn GP-LDS dynamics."""

from __future__ import annotations

from math import factorial

import chex
import equinox as eqx
import jax
import numpy as np
import pytest
from conftest import active_ulp
from jax import numpy as jnp
from jax import random as jr
from omegaconf import OmegaConf

import jaxfads.observations  # noqa: F401 — register GLM subclass
from jaxfads import XFADS
from jaxfads.base import Observation
from jaxfads.constraints import _EPS
from jaxfads.dynamics import HidaMatern
from jaxfads.training import GaussianObservationMstep, batch_loss, train
from jaxfads.training.trainer import batch_elbo


def _analytic_hm(
    tau: float, *, sigma: float, rho: float, omega: float, order: int
) -> float:
    d = abs(float(tau))
    x = d / rho
    pref = factorial(order) / factorial(2 * order)
    decay = np.exp(-np.sqrt(2 * order + 1) * x)
    poly = sum(
        factorial(order + i)
        / (factorial(i) * factorial(order - i))
        * (np.sqrt(8 * order + 4) * x) ** (order - i)
        for i in range(order + 1)
    )
    return float((sigma**2) * np.cos(omega * d) * pref * decay * poly)


def _model_conf(
    *,
    kernels: list[dict],
    dt: float = 0.04,
    obs_dim: int = 8,
    likelihood: str = "Gaussian",
    approx_kwargs: dict | None = None,
    integrator: str = "Identity",
    state_dim: int | None = None,
    readout_init: str | None = "fa",
):
    if state_dim is None:
        state_dim = sum(
            (k.get("order", 0) + 1) * (1 if k.get("omega", 0.0) == 0.0 else 2)
            for k in kernels
        )
    return OmegaConf.create({
        "mode": "smooth",
        "observation_dim": obs_dim,
        "state_dim": state_dim,
        "dynamics": "HidaMatern",
        "integrator": integrator,
        "approx": "MVN",
        "approx_kwargs": approx_kwargs or {},
        "mc_size": 4,
        "seed": 0,
        "dropout": 0.0,
        "dyn_conf": {
            "dt": dt,
            "kernels": kernels,
            "input_dim": 0,
            "context_dim": 0,
        },
        "enc_conf": {
            "width": 16,
            "depth": 1,
            "dropout": None,
        },
        "obs_conf": {
            "model": "GLM",
            "likelihood": likelihood,
            "cov": [0.5] * obs_dim,
            "norm_readout": False,
            "readout_init": readout_init,
        },
    })


def _selection_matrix(dyn: HidaMatern) -> np.ndarray:
    k = dyn.latent_dim()
    l_dim = dyn.Af.shape[0]
    M = np.zeros((k, l_dim), dtype=np.float64)
    for row, (offset, scale) in enumerate(zip(dyn._offsets, dyn._scales, strict=True)):
        M[row, offset] = scale
    return M


@pytest.mark.parametrize("order", [0, 1, 2])
@pytest.mark.parametrize("omega", [0.0, 2.0])
@pytest.mark.parametrize("sigma", [0.01, 1.0, 10.0])
def test_hida_matern_lyapunov_and_autocovariance_identity(order, omega, sigma):
    """Af, Qf, Q0 satisfy Lyapunov stationarity and match analytical hm(n * dt)."""
    dt, rho = 0.04, 0.5
    expected_dim = (order + 1) * (1 if omega == 0.0 else 2)
    dyn = HidaMatern(
        OmegaConf.create({
            "dt": dt,
            "state_dim": expected_dim,
            "kernels": [{"sigma": sigma, "rho": rho, "omega": omega, "order": order}],
        }),
        key=jr.key(0),
    )

    assert dyn.Af.shape == (expected_dim, expected_dim)
    assert dyn.latent_dim() == 1
    Q0, Qf = dyn.prior_and_noise_cov()
    Af_np, Q0_np, Qf_np = np.asarray(dyn.Af), np.asarray(Q0), np.asarray(Qf)

    ulp = active_ulp()
    # Unit-diagonal correlation-scaled Q0 (independent of sigma) and Lyapunov identity
    np.testing.assert_allclose(
        np.diag(Q0_np), np.ones(expected_dim), rtol=0.0, atol=10 * ulp
    )
    np.testing.assert_allclose(
        Af_np @ Q0_np @ Af_np.T + Qf_np, Q0_np, rtol=0.0, atol=10 * ulp
    )

    # Multi-step GP autocovariance M Af^n Q0 M^T == hm(n * dt)
    M = _selection_matrix(dyn)
    for lag_steps in (0, 1, 5, 10):
        A_n = np.linalg.matrix_power(Af_np, lag_steps)
        acov = float((M @ A_n @ Q0_np @ M.T)[0, 0])
        expected = _analytic_hm(
            lag_steps * dt, sigma=sigma, rho=rho, omega=omega, order=order
        )
        np.testing.assert_allclose(acov, expected, rtol=0.0, atol=10 * ulp * sigma**2)


@pytest.mark.parametrize("order", [0, 1, 2])
@pytest.mark.parametrize("omega", [0.0, 2.0])
@pytest.mark.parametrize("dt", [0.01, 0.04, 0.1])
def test_xfads_hida_matern_mvn_roundtrip(order, omega, dt):
    """XFADS initializes noise and prior_natural to recover (Qf, Q0) accurately."""
    kernels = [{"sigma": 0.01, "rho": 0.5, "omega": omega, "order": order}]
    conf = _model_conf(kernels=kernels, dt=dt, obs_dim=4, readout_init=None)
    model = XFADS(conf, jr.key(0))

    Q0_true, Qf_true = model.dynamics.prior_and_noise_cov()
    approx = model.approx
    _, Qf_rec = approx.unpack(approx.canon_to_moment(approx.free_to_canon(model.noise)))
    _, Q0_rec = approx.unpack(approx.natural_to_moment(model.prior_natural()))

    chex.assert_tree_all_finite((Qf_rec, Q0_rec))
    # MVN free/canon/moment/natural conversions inject _EPS diagonal damping.
    chex.assert_trees_all_close(Qf_rec, Qf_true, rtol=0.0, atol=50 * _EPS)
    chex.assert_trees_all_close(Q0_rec, Q0_true, rtol=0.0, atol=16 * _EPS)


def test_hida_matern_validation_and_rank_modes():
    """Validate MVN layout rules, integrator requirement, and config checks."""
    # Low-rank full-covariance MVN (rank = K < L) is supported
    kernels_mixed = [
        {"sigma": 1.0, "rho": 0.5, "omega": 0.0, "order": 1},  # dim 2
        {"sigma": 1.5, "rho": 0.8, "omega": 1.5, "order": 0},  # dim 2
    ]
    model_lr = XFADS(
        _model_conf(
            kernels=kernels_mixed,
            approx_kwargs={"rank": 2},
            readout_init=None,
        ),
        jr.key(0),
    )
    assert model_lr.observation.readout.weight.shape == (8, 2)
    assert model_lr.observation.supports_moment_likelihood
    assert model_lr.approx.rank == 2
    assert model_lr.approx.is_full
    assert not model_lr.approx.is_diagonal

    # Diagonal MVN (rank=0) is allowed when L == K (all order=0, omega=0)
    kernels_diag = [
        {"sigma": 1.0, "rho": 0.5, "omega": 0.0, "order": 0},
        {"sigma": 2.0, "rho": 1.0, "omega": 0.0, "order": 0},
    ]
    model_diag = XFADS(
        _model_conf(
            kernels=kernels_diag,
            approx_kwargs={"rank": 0},
            readout_init=None,
        ),
        jr.key(0),
    )
    assert model_diag.approx.rank == 0
    assert model_diag.approx.is_diagonal
    assert not model_diag.approx.is_full

    # Diagonal MVN (rank=0) is rejected when L > K
    with pytest.raises(ValueError, match="full-covariance MVN"):
        XFADS(
            _model_conf(
                kernels=kernels_mixed,
                approx_kwargs={"rank": 0},
                readout_init=None,
            ),
            jr.key(0),
        )

    # External numerical integrators are rejected
    for bad_integrator in ("Euler", "RK4"):
        with pytest.raises(TypeError, match="integrator='Identity'"):
            XFADS(
                _model_conf(
                    kernels=kernels_mixed,
                    integrator=bad_integrator,
                    readout_init=None,
                ),
                jr.key(0),
            )

    # State dim mismatch and empty kernels fail fast
    with pytest.raises(ValueError, match="state_dim mismatch"):
        XFADS(
            _model_conf(kernels=kernels_mixed, state_dim=3, readout_init=None),
            jr.key(0),
        )
    with pytest.raises(ValueError, match="at least one kernel"):
        XFADS(
            _model_conf(kernels=[], state_dim=0, readout_init=None),
            jr.key(0),
        )

    # Custom Observation lacking eloglik_moments fails fast even when L == K
    class _MomentlessObs(Observation):
        def __init__(self, conf, key):
            del key
            self.conf = conf

        def eloglik(self, key, t, moment, y, approx, mc_size):
            del key, t, moment, y, approx, mc_size
            return jnp.asarray(0.0)

        def initialize(self, t, y, u, c):
            del t, y, u, c
            return self

    conf_custom = _model_conf(kernels=kernels_diag, readout_init=None)
    conf_custom.obs_conf = OmegaConf.create({"model": "_MomentlessObs"})
    obs_stub = _MomentlessObs(conf_custom.obs_conf, jr.key(0))
    assert not obs_stub.supports_moment_likelihood
    with pytest.raises(NotImplementedError, match="eloglik_moments"):
        obs_stub.eloglik_moments(
            jnp.asarray(0), jnp.zeros((2,)), jnp.eye(2), jnp.zeros((4,))
        )
    with pytest.raises(NotImplementedError, match="eloglik_moments"):
        XFADS(conf_custom, jr.key(0))


def test_hida_matern_prior_and_noise_cov_cached_and_dtype_locked():
    """HidaMatern caches NumPy assembly, keeps only Af as a leaf, and locks dtype."""
    dyn = HidaMatern(
        OmegaConf.create({
            "dt": 0.04,
            "state_dim": 4,
            "kernels": [
                {"sigma": 1.0, "rho": 0.5, "omega": 0.0, "order": 1},
                {"sigma": 1.5, "rho": 0.8, "omega": 1.5, "order": 0},
            ],
        }),
        key=jr.key(0),
    )

    # Only Af is stored as an Equinox array leaf (no dead Q0/Qf leaves).
    leaves = jax.tree.leaves(eqx.filter(dyn, eqx.is_inexact_array))
    assert len(leaves) == 1
    chex.assert_trees_all_close(leaves[0], dyn.Af, rtol=0.0, atol=0.0)

    q0_a, qf_a = dyn.prior_and_noise_cov()
    q0_b, qf_b = dyn.prior_and_noise_cov()
    assert q0_a.dtype == dyn.Af.dtype
    assert qf_a.dtype == dyn.Af.dtype
    chex.assert_trees_all_close((q0_a, qf_a), (q0_b, qf_b), rtol=0.0, atol=0.0)


@pytest.mark.parametrize("likelihood", ["Gaussian", "Poisson"])
def test_hida_matern_projection_matches_padded_readout(likelihood):
    """Projected K-dim readout matches dense padded H = C @ M in L-dim space."""
    kernels = [
        {"sigma": 1.2, "rho": 0.5, "omega": 0.0, "order": 1},  # dim 2
        {"sigma": 0.8, "rho": 0.7, "omega": 1.5, "order": 0},  # dim 2
    ]  # K = 2, L = 4
    obs_dim, n_trials, n_steps = 6, 4, 10
    conf_hm = _model_conf(
        kernels=kernels,
        obs_dim=obs_dim,
        likelihood=likelihood,
        readout_init="fa",
    )
    model_hm = XFADS(conf_hm, jr.key(0))
    t = jnp.broadcast_to(jnp.arange(n_steps), (n_trials, n_steps))
    if likelihood == "Poisson":
        y = jr.poisson(jr.key(1), jnp.ones((n_trials, n_steps, obs_dim))).astype(
            jnp.result_type(1.0)
        )
    else:
        y = jr.normal(jr.key(1), (n_trials, n_steps, obs_dim))
    u = jnp.zeros((n_trials, n_steps, 0))
    c = jnp.zeros((n_trials, n_steps, 0))

    # FA initialization produces (obs_dim, K) readout weight
    model_hm = model_hm.initialize(t, y, u, c)
    assert model_hm.observation.readout.weight.shape == (obs_dim, 2)

    # Build a reference model in full L-space with padded readout H = C @ M
    conf_pad = OmegaConf.create({
        "mode": "smooth",
        "observation_dim": obs_dim,
        "state_dim": 4,
        "dynamics": "Identity",
        "integrator": "Identity",
        "approx": "MVN",
        "approx_kwargs": {},
        "mc_size": 4,
        "seed": 0,
        "dropout": 0.0,
        "dyn_conf": {"input_dim": 0, "context_dim": 0},
        "enc_conf": {"width": 16, "depth": 1, "dropout": None},
        "obs_conf": {
            "model": "GLM",
            "likelihood": likelihood,
            "cov": [0.5] * obs_dim,
            "norm_readout": False,
            "readout_init": None,
        },
    })
    # Evaluate under full IEEE matmul precision so Ampere+ GPU TF32 does not
    # obscure exact equivalence between C @ (M @ z) and (C @ M) @ z.
    ulp = active_ulp()
    with jax.default_matmul_precision("highest"):
        C_k = model_hm.observation.readout.weight
        b_k = model_hm.observation.readout.layer.bias
        M = jnp.asarray(_selection_matrix(model_hm.dynamics), dtype=C_k.dtype)
        model_pad = XFADS(conf_pad, jr.key(0))
        obs_pad = model_pad.observation.set_readout(weight=C_k @ M, bias=b_k)
        model_pad = eqx.tree_at(lambda m: m.observation, model_pad, obs_pad)

        _, moment, moment_p = model_hm(t, y, u, c, key=jr.key(2))
        mean_f, cov_f = model_hm.latent_moments(moment)
        assert mean_f.shape == (n_trials, n_steps, 2)
        assert cov_f.shape == (n_trials, n_steps, 2, 2)

        elbo_key = jr.key(3)
        elbo_hm = batch_elbo(model_hm, elbo_key, t, moment, moment_p, y, beta=0.7)
        elbo_pad = batch_elbo(model_pad, elbo_key, t, moment, moment_p, y, beta=0.7)
        # Poisson is algebraically exact (pure ULP rounding); Gaussian differs by
        # _EPS covariance damping applied in K-space vs L-space.
        elbo_atol = 32 * _EPS if likelihood == "Gaussian" else 16 * ulp
        chex.assert_trees_all_close(elbo_hm, elbo_pad, rtol=0.0, atol=elbo_atol)

        if likelihood == "Gaussian":
            forward = (None, moment, moment_p)
            mstep = GaussianObservationMstep(update_rate=1.0)
            upd_hm = mstep(model_hm, (t, y, u, c), forward, key=jr.key(4))
            upd_pad = mstep(model_pad, (t, y, u, c), forward, key=jr.key(4))
            chex.assert_trees_all_close(
                upd_hm.observation.likelihood.cov(),
                upd_pad.observation.likelihood.cov(),
                rtol=0.0,
                atol=10 * ulp,
            )


def test_hida_matern_trainer_conflict_and_automatic_freezing():
    """Default mvn_noise fails loudly; omitting it automatically freezes prior/Af."""
    kernels = [
        {"sigma": 1.0, "rho": 0.5, "omega": 0.0, "order": 1},
        {"sigma": 1.0, "rho": 0.8, "omega": 1.5, "order": 0},
    ]
    obs_dim, n_steps = 6, 12
    n_devices = jax.device_count()
    batch_size = n_devices * ((4 + n_devices - 1) // n_devices)
    n_trials = 2 * batch_size
    model = XFADS(
        _model_conf(kernels=kernels, obs_dim=obs_dim, readout_init=None),
        jr.key(0),
    )
    data = (
        jnp.broadcast_to(jnp.arange(n_steps), (n_trials, n_steps)),
        jr.normal(jr.key(1), (n_trials, n_steps, obs_dim)),
        jnp.zeros((n_trials, n_steps, 0)),
        jnp.zeros((n_trials, n_steps, 0)),
    )

    noise_before = jnp.copy(model.noise)
    prior_before = jnp.copy(model.unconstrained_prior_natural)
    af_before = jnp.copy(model.dynamics.Af)
    readout_before = jnp.copy(model.observation.readout.weight)

    # Default trainer config includes mvn_noise -> must fail before mutating noise
    with pytest.raises(ValueError, match="conflicts with model-frozen paths"):
        train(model, data, conf={"max_epoch": 1, "batch_size": batch_size})

    # Omitting mvn_noise (even with redundant user freeze_paths) trains cleanly
    trained = train(
        model,
        data,
        conf={
            "max_epoch": 2,
            "batch_size": batch_size,
            "learning_rate": 1e-2,
            "seed": 0,
            "freeze_paths": ["noise"],
            "model_transformations": [{"name": "gaussian_observation"}],
        },
    )

    chex.assert_trees_all_close(trained.dynamics.Af, af_before, atol=0.0, rtol=0.0)
    chex.assert_trees_all_close(trained.noise, noise_before, atol=0.0, rtol=0.0)
    chex.assert_trees_all_close(
        trained.unconstrained_prior_natural, prior_before, atol=0.0, rtol=0.0
    )
    assert not bool(jnp.allclose(trained.observation.readout.weight, readout_before))
    loss = batch_loss(trained, data, jr.key(9))
    chex.assert_tree_all_finite(loss)


def test_hida_matern_save_load_roundtrip(tmp_path):
    """XFADS with HidaMatern round-trips identically through save/load."""
    kernels = [
        {"sigma": 1.0, "rho": 0.5, "omega": 0.0, "order": 1},
        {"sigma": 1.5, "rho": 0.8, "omega": 2.0, "order": 0},
    ]
    obs_dim, n_steps = 6, 10
    n_devices = jax.device_count()
    batch_size = n_devices * ((4 + n_devices - 1) // n_devices)
    n_trials = batch_size
    model = XFADS(
        _model_conf(kernels=kernels, obs_dim=obs_dim, readout_init=None),
        jr.key(0),
    )
    data = (
        jnp.broadcast_to(jnp.arange(n_steps), (n_trials, n_steps)),
        jr.normal(jr.key(1), (n_trials, n_steps, obs_dim)),
        jnp.zeros((n_trials, n_steps, 0)),
        jnp.zeros((n_trials, n_steps, 0)),
    )
    trained = train(
        model,
        data,
        conf={
            "max_epoch": 1,
            "batch_size": batch_size,
            "learning_rate": 1e-3,
            "seed": 0,
            "model_transformations": [{"name": "gaussian_observation"}],
        },
    )

    save_path = tmp_path / "hida_matern_model.zip"
    XFADS.save(trained, save_path)
    loaded = XFADS.load(save_path)

    out_orig = trained(*data, key=jr.key(5))
    out_loaded = loaded(*data, key=jr.key(5))
    chex.assert_trees_all_close(out_loaded, out_orig, rtol=0.0, atol=0.0)
    chex.assert_trees_all_close(
        batch_loss(loaded, data, jr.key(6)),
        batch_loss(trained, data, jr.key(6)),
        rtol=0.0,
        atol=0.0,
    )
