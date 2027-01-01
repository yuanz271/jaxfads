"""Algorithm-level tests.

Focus:
- Consistency with the XFADS paper (Eq. 4 / Eq. 12 semantics)
- Mathematical correctness of exp-family conversions
- Numerical stability (nonfinite-safe MC aggregation)
- Basic functionality of filtering/smoothing primitives
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial as fpartial
from types import SimpleNamespace

import chex
import jax
import pytest
from jax import Array
from jax import numpy as jnp
from jax import random as jr

from jaxfads import core
from jaxfads.base import Dynamics
from jaxfads.core import expected_predictive_moment
from jaxfads.dynamics import Identity
from jaxfads.vi import elbo

# -----------------------------------------------------------------------------
# Filtering / smoothing shape + finiteness
# -----------------------------------------------------------------------------


class _DummyModel:
    """Minimal model duck-typing XFADS for core inference tests."""

    def __init__(self, approx, state_dim: int, mc_size: int = 1, cov: float = 1.0):
        self.approx = approx
        self.conf = SimpleNamespace(mc_size=mc_size)
        ident = Identity(SimpleNamespace(state_dim=state_dim), key=jr.key(0))
        self.transition = ident
        self.noise = approx.free_from_kw(scale=cov)

    def prior_natural(self):
        return self.approx.moment_to_natural(
            self.approx.canon_to_moment(
                self.approx.free_to_canon(self.approx.free_from_kw(scale=1.0))
            )
        )


def test_filter_shapes_and_finite(diag):
    state_dim, T = 2, 4
    model = _DummyModel(diag, state_dim)
    key = jr.key(0)
    param_dim = diag.param_size()

    alpha = jnp.zeros((T, param_dim))
    u = jnp.zeros((T, 0))
    c = jnp.zeros((T, 0))

    nature_f, moment_f, moment_p = core.filter(model, key, jnp.arange(T), alpha, u, c)

    for arr in (nature_f, moment_f, moment_p):
        chex.assert_shape(arr, (T, param_dim))
        chex.assert_tree_all_finite(arr)


def test_causal_reindexed_identity(diag):
    """Causal mode uses code indexing: lambda_t = check_lambda_t + beta_t."""
    state_dim, T = 2, 6
    model = _DummyModel(diag, state_dim)
    key = jr.key(10)
    param_dim = diag.param_size()

    alpha = jr.normal(jr.key(11), (T, param_dim)) * 0.05
    beta = jr.normal(jr.key(12), (T, param_dim)) * 0.05
    u = jnp.zeros((T, 0))
    c = jnp.zeros((T, 0))

    check_nature, _, _ = core.filter(model, key, jnp.arange(T), alpha, u, c)
    nature, moment, moment_p = core.causal(model, key, jnp.arange(T), alpha, beta, u, c)

    chex.assert_trees_all_close(nature, check_nature + beta, atol=1e-6)
    chex.assert_shape(moment, (T, param_dim))
    chex.assert_shape(moment_p, (T, param_dim))
    chex.assert_tree_all_finite(moment)
    chex.assert_tree_all_finite(moment_p)


def test_causal_zero_beta_reduces_to_alpha_filter(diag):
    """If beta is zero, causal matches alpha-only filtering."""
    state_dim, T = 2, 5
    model = _DummyModel(diag, state_dim)
    key = jr.key(20)
    param_dim = diag.param_size()

    alpha = jr.normal(jr.key(21), (T, param_dim)) * 0.05
    beta = jnp.zeros_like(alpha)
    u = jnp.zeros((T, 0))
    c = jnp.zeros((T, 0))

    check_nature, check_moment, check_moment_p = core.filter(
        model, key, jnp.arange(T), alpha, u, c
    )
    nature, moment, moment_p = core.causal(model, key, jnp.arange(T), alpha, beta, u, c)

    chex.assert_trees_all_close(nature, check_nature, atol=1e-6)
    chex.assert_trees_all_close(moment, check_moment, atol=1e-6)
    chex.assert_trees_all_close(moment_p, check_moment_p, atol=1e-6)


def test_causal_zero_beta_matches_filter_mc():
    """Zero-site causal matches filter exactly and with CRN-coupled predictions."""
    from jaxfads.distributions import MVN

    state_dim, T, mc_size = 3, 5, 16
    approx = MVN(dim=state_dim, rank=state_dim, use_sigma_points=False)
    model = _DummyModel(approx, state_dim, mc_size=mc_size, cov=0.05)
    key = jr.key(25)
    param_dim = approx.param_size()

    alpha = (
        jnp.zeros((T, param_dim))
        .at[:, :state_dim]
        .set(jr.normal(jr.key(26), (T, state_dim)) * 0.2)
    )
    beta = jnp.zeros_like(alpha)
    u = jnp.zeros((T, 0))
    c = jnp.zeros((T, 0))

    check_nature, check_moment, moment_p_f = core.filter(
        model, key, jnp.arange(T), alpha, u, c
    )
    nature, moment, moment_p = core.causal(model, key, jnp.arange(T), alpha, beta, u, c)

    assert jnp.array_equal(nature, check_nature)
    assert jnp.array_equal(moment, check_moment)
    chex.assert_trees_all_close(moment_p, moment_p_f, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    "rank,use_sigma_points",
    [(0, True), (0, False), (2, True), (2, False)],
)
def test_single_step_inference_modes(rank, use_sigma_points):
    """T == 1 works across filter, smooth, causal, and nofilt for both layouts."""
    from jaxfads.distributions import MVN

    state_dim, T = 2, 1
    approx = MVN(dim=state_dim, rank=rank, use_sigma_points=use_sigma_points)
    model = _DummyModel(approx, state_dim, mc_size=8, cov=0.05)
    key = jr.key(27)
    param_dim = approx.param_size()

    alpha = jnp.zeros((T, param_dim)).at[:, :state_dim].set(0.3)
    beta = jnp.zeros((T, param_dim))
    u = jnp.zeros((T, 0))
    c = jnp.zeros((T, 0))

    cases = (
        core.filter(model, key, jnp.arange(T), alpha, u, c),
        core.smooth(model, key, jnp.arange(T), alpha, beta, u, c),
        core.causal(model, key, jnp.arange(T), alpha, beta, u, c),
        core.nofilt(
            model, key, jnp.arange(T), model.prior_natural()[None] + alpha, u, c
        ),
    )
    for nature, moment, moment_p in cases:
        for arr in (nature, moment, moment_p):
            chex.assert_shape(arr, (T, param_dim))
            chex.assert_tree_all_finite(arr)


def test_causal_predictive_moments_pair_with_reconstructed_posterior(diag):
    """core.causal must propagate moment_p[t] from reconstructed moment[t-1], not filter check_moment[t-1]."""
    state_dim, T = 2, 5
    model = _DummyModel(diag, state_dim)
    key = jr.key(30)
    param_dim = diag.param_size()

    alpha = jnp.zeros((T, param_dim)).at[:, :state_dim].set(0.2)
    beta = jnp.zeros((T, param_dim)).at[:-1, :state_dim].set(1.5)
    u = jnp.zeros((T, 0))
    c = jnp.zeros((T, 0))

    _, _, filter_moment_p = core.filter(model, key, jnp.arange(T), alpha, u, c)
    _, moment, moment_p = core.causal(model, key, jnp.arange(T), alpha, beta, u, c)

    # With Identity dynamics + Q=I, predictive mean equals previous posterior mean
    # and predictive cov equals previous posterior cov + Q.
    mean_post, cov_post = jax.vmap(diag.unpack)(moment)
    mean_pred, cov_pred = jax.vmap(diag.unpack)(moment_p)
    mean_filt_pred, _ = jax.vmap(diag.unpack)(filter_moment_p)

    chex.assert_trees_all_close(mean_pred[1:], mean_post[:-1], atol=1e-5)
    chex.assert_trees_all_close(
        cov_pred[1:], cov_post[:-1] + jnp.eye(state_dim), atol=1e-5
    )
    assert float(jnp.max(jnp.abs(mean_pred[1:] - mean_filt_pred[1:]))) > 0.5


def test_causal_zero_site_mc_reuses_filter_keys():
    """Zero-site causal predictions must reuse each filter propagation key."""
    from jaxfads.distributions import MVN

    state_dim, T, mc_size = 3, 5, 16
    approx = MVN(dim=state_dim, rank=state_dim, use_sigma_points=False)
    model = _DummyModel(approx, state_dim, mc_size=mc_size, cov=0.05)
    key = jr.key(40)
    param_dim = approx.param_size()

    alpha = jnp.zeros((T, param_dim))
    beta = jnp.zeros((T, param_dim))
    u = jnp.zeros((T, 0))
    c = jnp.zeros((T, 0))

    _, moment, moment_p = core.causal(model, key, jnp.arange(T), alpha, beta, u, c)

    chex.assert_trees_all_close(moment_p, moment, atol=1e-5)
    kl = jax.vmap(approx.kl)(moment, moment_p)
    assert float(jnp.max(kl)) < 1e-6


def test_nofilt_shapes_and_finite():
    """core.nofilt passes alpha straight through with valid shapes and finiteness."""
    from jaxfads.distributions import MVN

    state_dim, T = 3, 6
    approx = MVN(dim=state_dim, rank=state_dim)
    model = _DummyModel(approx, state_dim, mc_size=2)
    param_dim = approx.param_size()
    alpha = jnp.vstack([model.prior_natural()] * T)
    u = jnp.zeros((T, 0))
    c = jnp.zeros((T, 0))

    nature, moment, moment_p = core.nofilt(model, jr.key(1), jnp.arange(T), alpha, u, c)

    for arr in (nature, moment, moment_p):
        chex.assert_shape(arr, (T, param_dim))
        chex.assert_tree_all_finite(arr)
    chex.assert_trees_all_close(nature, alpha, atol=1e-6)


def test_initial_predictive_moment_is_prior_with_positive_kl(diag):
    """At t=0, moment_p[0] must be the prior p(z_1), giving positive KL when q(z_1) != p(z_1)."""
    state_dim, T = 2, 4
    model = _DummyModel(diag, state_dim)
    prior_nat = model.prior_natural()
    prior_mom = diag.natural_to_moment(prior_nat)
    param_dim = diag.param_size()

    # Nonzero linear-term update shifts the posterior mean away from the prior.
    site = jnp.zeros((T, param_dim)).at[:, :state_dim].set(1.0)
    beta = jnp.zeros((T, param_dim)).at[:, :state_dim].set(0.5)
    u = jnp.zeros((T, 0))
    c = jnp.zeros((T, 0))

    cases = [
        core.filter(model, jr.key(0), jnp.arange(T), site, u, c),
        core.smooth(model, jr.key(0), jnp.arange(T), site, beta, u, c),
        core.causal(model, jr.key(0), jnp.arange(T), site, beta, u, c),
        core.nofilt(model, jr.key(0), jnp.arange(T), prior_nat[None] + site, u, c),
    ]
    for _nature, moment, moment_p in cases:
        chex.assert_trees_all_close(moment_p[0], prior_mom, atol=1e-6)
        assert float(diag.kl(moment[0], moment_p[0])) > 0.1


# -----------------------------------------------------------------------------
# Paper semantics: Eq (4) predictive moment and Eq (12) expected predictive moment
# -----------------------------------------------------------------------------


class _Nonlinear(Dynamics):
    """Small nonlinear dynamics used only for algorithm tests."""

    f: Callable[..., Array]

    def __init__(self, conf, key):
        from jaxfads import nn

        self.conf = conf
        self.f = nn.make_mlp(
            conf.state_dim + conf.input_dim,
            conf.state_dim,
            conf.width,
            conf.depth,
            key=key,
            activation=jax.nn.tanh,
            final_bias=False,
            dropout=conf.dropout,
        )

    def eval(self, z: Array, u: Array, c: Array, *, key=None) -> Array:
        x = jnp.concatenate((z, u), axis=-1)
        return z + self.f(x, key=key)


def _make_nonlinear(spec, key):
    return Dynamics.get_subclass(_Nonlinear.__name__)(
        SimpleNamespace(
            state_dim=spec["state_dim"],
            input_dim=spec["input_dim"],
            width=spec["width"],
            depth=spec["depth"],
            dropout=None,
        ),
        key=key,
    )


def test_predictive_moment_is_conditional_moment(diag, spec):
    """Eq (4): predictive_moment(mu, noise) encodes E[T(z_t) | z_{t-1}]."""
    key = jr.key(0)
    state_dim = spec["state_dim"]

    f = _make_nonlinear(spec, key)

    # Transition noise in moment form
    noise = diag.canon_to_moment(diag.free_to_canon(diag.free_from_kw(scale=1.0)))

    z = jr.normal(key, (state_dim,))
    u = jr.normal(key, (spec["input_dim"],))
    mu = f(z, u, jnp.zeros((0,)))

    stats = diag.predictive_moment(mu, noise)
    chex.assert_shape(stats, (diag.param_size(),))
    chex.assert_tree_all_finite(stats)

    mean, cov = diag.unpack(stats)
    chex.assert_trees_all_close(mean, mu, atol=1e-6)
    _, Q = diag.unpack(noise)
    chex.assert_trees_all_close(cov, Q, atol=1e-5)


def test_expected_predictive_moment_is_finite(diag, spec):
    """Eq (12): expected predictive moment is finite for a well-behaved model."""
    key = jr.key(0)
    state_dim = spec["state_dim"]

    f = _make_nonlinear(spec, key)
    noise = diag.canon_to_moment(diag.free_to_canon(diag.free_from_kw(scale=1.0)))

    mp = diag.pack(jr.normal(key, (state_dim,)), jnp.eye(state_dim))
    u = jr.normal(key, (spec["input_dim"],))

    result = expected_predictive_moment(
        key,
        mp,
        u,
        jnp.zeros((0,)),
        f,
        noise,
        diag,
        mc_size=10,
    )
    chex.assert_shape(result, (diag.param_size(),))
    chex.assert_tree_all_finite(result)


# -----------------------------------------------------------------------------
# Numerical stability: nonfinite-safe MC aggregation
# -----------------------------------------------------------------------------


def _threshold_dynamics(
    z: Array, u: Array, c: Array, *, key: Array | None = None, radius: float = 3.0
) -> Array:
    """Dynamics that return NaN when any |z_i| > radius."""
    del u, c, key
    safe = jnp.all(jnp.abs(z) <= radius)
    return jnp.where(safe, z * 0.9, jnp.full_like(z, jnp.nan))


def test_expected_predictive_moment_partial_invalid():
    """When some MC samples produce NaN, the output should still be finite."""
    from jaxfads.distributions import MVN

    state_dim, mc_size = 4, 64
    key = jr.key(42)

    # Pinned to use_sigma_points=False: this test is specifically about MC
    # sample masking (see docstring); sigma points are covered separately by
    # test_expected_predictive_moment_sigma_points_partial_invalid below.
    approx = MVN(dim=state_dim, rank=state_dim, use_sigma_points=False)
    noise = approx.canon_to_moment(approx.free_to_canon(approx.free_from_kw(scale=1.0)))

    mp = approx.pack(jnp.zeros(state_dim), 25.0 * jnp.eye(state_dim))
    f = fpartial(_threshold_dynamics, radius=3.0)

    result = jax.jit(
        lambda k: expected_predictive_moment(
            k, mp, jnp.zeros(0), jnp.zeros(0), f, noise, approx, mc_size
        )
    )(key)

    assert jnp.all(jnp.isfinite(result))
    chex.assert_shape(result, (approx.param_size(),))


def test_expected_predictive_moment_all_invalid(diag):
    """When all MC samples produce NaN, the result should be non-finite."""
    state_dim, mc_size = 2, 16
    key = jr.key(99)

    noise = diag.canon_to_moment(diag.free_to_canon(diag.free_from_kw(scale=1.0)))

    mp = diag.pack(jnp.zeros(state_dim), jnp.eye(state_dim))
    u, c = jnp.zeros(0), jnp.zeros(0)
    f = fpartial(_threshold_dynamics, radius=0.001)

    result = jax.jit(
        lambda k: expected_predictive_moment(k, mp, u, c, f, noise, diag, mc_size)
    )(key)

    chex.assert_shape(result, (diag.param_size(),))
    assert not jnp.all(jnp.isfinite(result))


# -----------------------------------------------------------------------------
# transition_points: symmetric Hadamard sigma points vs. plain MC
# -----------------------------------------------------------------------------


def test_transition_points_sigma_points_exact_for_linear_transition():
    """Discriminative test for the transition-point propagation policy: for a linear
    transition, symmetric Hadamard sigma points' predicted mean/covariance
    exactly matches the true linear-Gaussian pushforward
    (mean_true = A @ mean + b, cov_true = A @ cov @ A.T + Q); plain MC at
    a matched point count does not (residual sampling error)."""
    from jaxfads.distributions import MVN

    state_dim = 3
    key = jr.key(7)

    approx_sp = MVN(dim=state_dim, rank=state_dim, use_sigma_points=True)
    approx_mc = MVN(dim=state_dim, rank=state_dim, use_sigma_points=False)

    A = 0.9 * jnp.eye(state_dim) + 0.05 * jr.normal(jr.key(1), (state_dim, state_dim))
    b = jr.normal(jr.key(2), (state_dim,))

    def f(z, u, c, *, key=None):
        del u, c, key
        return A @ z + b

    mean = jr.normal(jr.key(3), (state_dim,))
    cov_free = jr.normal(jr.key(4), (state_dim, state_dim))
    cov = cov_free @ cov_free.T + 0.5 * jnp.eye(state_dim)
    mp = approx_sp.pack(mean, cov)

    noise = approx_sp.canon_to_moment(
        approx_sp.free_to_canon(approx_sp.free_from_kw(scale=0.3))
    )
    _, Q = approx_sp.unpack(noise)

    mean_true = A @ mean + b
    cov_true = A @ cov @ A.T + Q

    u, c = jnp.zeros(0), jnp.zeros(0)
    pts_sp, _ = approx_sp.transition_points(key, mp, mc_size=1)
    mc_size_matched = pts_sp.shape[0]

    result_sp = expected_predictive_moment(
        key, mp, u, c, f, noise, approx_sp, mc_size_matched
    )
    mean_sp, cov_sp = approx_sp.unpack(result_sp)
    chex.assert_trees_all_close(mean_sp, mean_true, atol=1e-4)
    chex.assert_trees_all_close(cov_sp, cov_true, atol=1e-4)

    result_mc = expected_predictive_moment(
        key, mp, u, c, f, noise, approx_mc, mc_size_matched
    )
    _, cov_mc = approx_mc.unpack(result_mc)
    # MC at the same point count has residual sampling error -- it should
    # not land anywhere near sigma points' tolerance for the same comparison.
    assert not jnp.allclose(cov_mc, cov_true, atol=1e-4)


def _coord_threshold_dynamics(
    z: Array,
    u: Array,
    c: Array,
    *,
    key: Array | None = None,
    coord: int = 0,
    threshold: float = 1.0,
) -> Array:
    """Dynamics that return NaN when z[coord] > threshold."""
    del u, c, key
    invalid = z[coord] > threshold
    return jnp.where(invalid, jnp.full_like(z, jnp.nan), z * 0.9)


def test_expected_predictive_moment_sigma_points_partial_invalid():
    """When some deterministic sigma points produce NaN, weighted-masking
    renormalization still returns a finite predictive moment."""
    from jaxfads.distributions import MVN

    state_dim = 2
    key = jr.key(11)

    approx = MVN(dim=state_dim, rank=state_dim, use_sigma_points=True)
    noise = approx.canon_to_moment(approx.free_to_canon(approx.free_from_kw(scale=1.0)))
    mp = approx.pack(jnp.zeros(state_dim), jnp.eye(state_dim))
    u, c = jnp.zeros(0), jnp.zeros(0)

    # Symmetric Hadamard points at mean=0, cov=I have coord-0 in {-1, +1};
    # threshold=0.5 masks the +1 half while leaving the -1 half valid.
    f = fpartial(_coord_threshold_dynamics, coord=0, threshold=0.5)

    result = expected_predictive_moment(key, mp, u, c, f, noise, approx, mc_size=4)
    chex.assert_shape(result, (approx.param_size(),))
    assert jnp.all(jnp.isfinite(result))


def test_hadamard_sigma_points_dimension_invariant_on_decoupled_cubic():
    """Padding a 1-D cubic nonlinearity with decoupled linear modes must not
    cause O(D) straddling error in the predicted 1st/2nd moments."""
    from jaxfads.distributions import MVN

    u, c = jnp.zeros(0), jnp.zeros(0)

    def _run_dim(dim: int):
        approx = MVN(dim=dim, rank=dim, use_sigma_points=True)
        mean = jnp.zeros(dim).at[0].set(0.5)
        cov = jnp.eye(dim)
        mp = approx.pack(mean, cov)
        noise = approx.canon_to_moment(
            approx.free_to_canon(approx.free_from_kw(scale=0.1))
        )

        def f(z, _u, _c, *, key=None):
            del _u, _c, key
            return z.at[0].set(z[0] - 0.1 * z[0] ** 3)

        pred = expected_predictive_moment(jr.key(0), mp, u, c, f, noise, approx, 4)
        pm, pc = approx.unpack(pred)
        return pm[0], pc[0, 0]

    m2, v2 = _run_dim(2)
    m16, v16 = _run_dim(16)
    m32, v32 = _run_dim(32)
    chex.assert_trees_all_close(m16, m2, atol=1e-5)
    chex.assert_trees_all_close(m32, m2, atol=1e-5)
    chex.assert_trees_all_close(v16, v2, atol=1e-5)
    chex.assert_trees_all_close(v32, v2, atol=1e-5)


# -----------------------------------------------------------------------------
# ELBO correctness
# -----------------------------------------------------------------------------


def _eloglik_stub(key, t, mp, y, approx, mc_size):
    del key, t, mp, approx, mc_size
    return jnp.sum(y)


def test_elbo_matches_manual(diag):
    mean = jnp.array([0.2, -0.1])
    cov = jnp.diag(jnp.array([1.0, 2.0]))
    mp = diag.pack(mean, cov)
    mp_p = diag.pack(jnp.zeros(2), jnp.eye(2))
    y = jnp.array([1.0, 2.0])

    expected = _eloglik_stub(None, None, None, y, None, None) - diag.kl(mp, mp_p)
    value = elbo(
        jr.key(0),
        jnp.array(0),
        mp,
        mp_p,
        y,
        _eloglik_stub,
        diag,
        mc_size=1,
    )

    chex.assert_trees_all_close(value, expected)
