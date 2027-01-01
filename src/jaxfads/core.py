"""
Core filtering and smoothing algorithms for XFADS.

This module implements the fundamental algorithms for XFADS,
including forward filtering and bidirectional smoothing
using variational inference in exponential family approximations.
"""

from collections.abc import Callable
from enum import StrEnum, auto
from functools import partial

import equinox as eqx
import jax
from jax import Array
from jax import numpy as jnp
from jax import random as jrnd
from jax.lax import scan

from .base import Approx

__all__ = [
    "Mode",
    "causal",
    "expected_predictive_moment",
    "filter",
    "nofilt",
    "propagate_transition_points",
    "smooth",
]


def propagate_transition_points(
    key: Array,
    moment: Array,
    u: Array,
    c: Array,
    f: Callable[..., Array],
    approx: Approx,
    mc_size: int,
) -> tuple[Array, Array]:
    """Push a weighted point set from ``approx.transition_points`` through
    the one-step transition ``f``, with **no** noise added.

    Returns ``(zs, weights)``: the propagated points and their weights,
    shape ``(n_points, state_dim)`` and ``(n_points,)`` respectively.
    ``n_points`` may differ from ``mc_size`` -- deterministic
    ``transition_points`` overrides (e.g. symmetric Hadamard sigma
    points) return a fixed count regardless of the requested ``mc_size``.

    Shared by :func:`expected_predictive_moment`, which adds noise afterward
    via ``approx.predictive_moment`` for the filtering-time predictive
    distribution ``p(z_t)``. The transition/process noise ``Q`` is supplied
    separately to that predictive-moment operation.

    Parameters
    ----------
    key : PRNGKeyArray
        Random key for sampling.
    moment : Array
        Moment parameters of the state distribution to propagate,
        ``q(z_{t-1})``.
    u : Array, shape (input_dim,)
        Control/input vector.
    c : Array, shape (covariate_dim,)
        Covariate vector.
    f : Callable
        One-step transition callable.
    approx : Approx
        Exponential family approximation instance.
    mc_size : int
        Requested point/sample count; may be ignored by deterministic
        ``transition_points`` overrides.

    Notes
    -----
    The same ``key`` is intentionally reused for every point when
    evaluating ``f``. This keeps any stochastic regularisation inside
    ``f`` (e.g. dropout) fixed within the expectation.
    """
    key, subkey = jrnd.split(key)
    z, weights = approx.transition_points(subkey, moment, mc_size)
    n_points = z.shape[0]  # not mc_size -- deterministic policies may return
    # a different, fixed point count (e.g. symmetric Hadamard sigma points
    # return 2 * 2**ceil(log2(dim)), regardless of the mc_size argument).
    u_bc = jnp.broadcast_to(u, shape=(n_points,) + u.shape)
    c_bc = jnp.broadcast_to(c, shape=(n_points,) + c.shape)
    zs = jax.vmap(partial(f, key=key), in_axes=(0, 0, 0))(z, u_bc, c_bc)
    return zs, weights


def expected_predictive_moment(
    key: Array,
    moment: Array,
    u: Array,
    c: Array,
    f: Callable[..., Array],
    noise: Array,
    approx: Approx,
    mc_size: int,
) -> Array:
    """
    Compute expected predictive moment via a weighted point set from
    ``approx.transition_points`` (default: Monte Carlo; some ``Approx``
    implementations may override with a deterministic point set, e.g.
    symmetric Hadamard sigma points -- see
    ``docs/algorithm.md#transition-point-propagation``).

    Implements Eq (12): ``μ̄_t = E_{π(z_{t-1})}[μ_θ(z_{t-1})]``
    where ``μ_θ`` is the predictive moment function (Eq 4)
    ``μ_θ(z_{t-1}) = E_{p(z_t|z_{t-1})}[T(z_t)]``.

    Averaging is performed in moment-parameter space, i.e. the output of
    ``approx.predictive_moment``.

    Parameters
    ----------
    key : PRNGKeyArray
        Random key for sampling.
    moment : Array
        Moment parameters of current state distribution π(z_{t-1}).
    u : Array, shape (input_dim,)
        Control/input vector.
    c : Array, shape (covariate_dim,)
        Covariate vector.
    f : Callable
        One-step transition callable.
    noise : Array
        Transition noise parameters passed through to ``approx``.
    approx : Approx
        Exponential family approximation instance.
    mc_size : int
        Requested point/sample count; may be ignored by deterministic
        ``transition_points`` overrides.

    Returns
    -------
    Array
        Expected predictive moment parameters (i.e. weighted-averaged
        ``E[T(z_t) | z_{t-1}]``).

    Notes
    -----
    The same ``key`` is intentionally reused for every point when
    evaluating ``f``.  This keeps any stochastic regularisation inside
    ``f`` (e.g. dropout) fixed within the expectation.

    Non-finite handling:
    After computing per-point predictive moment, any point containing
    NaN or Inf values is masked out (its weight zeroed) before the
    weighted average. If every point is non-finite the result will itself
    be non-finite.
    """
    zs, weights = propagate_transition_points(key, moment, u, c, f, approx, mc_size)
    predictive_moment_samples = jax.vmap(
        partial(approx.predictive_moment, noise=noise)
    )(zs)

    # Non-finite safe weighted averaging. Strict generalization of the
    # former uniform-weight reduction (sum(safe)/n_valid): for weights
    # w_i = 1/mc_size, sum(w_valid*safe)/sum(w_valid) reduces to that
    # formula exactly.
    valid = jnp.all(jnp.isfinite(predictive_moment_samples), axis=-1)  # (n_points,)
    safe = jnp.where(valid[:, None], predictive_moment_samples, 0.0)
    w_valid = jnp.where(valid, weights, 0.0)
    w_sum = jnp.sum(w_valid)
    return jnp.where(
        w_sum > 0,
        jnp.sum(w_valid[:, None] * safe, axis=0) / w_sum,
        jnp.full(predictive_moment_samples.shape[-1:], jnp.nan),
    )


class Mode(StrEnum):
    """
    Enumeration of inference modes for XFADS.

    Attributes
    ----------
    FILTER : str
        Filtering mode using alpha-only updates.
    SMOOTH : str
        Smoothing mode using additive pseudo-observation updates.
    CAUSAL : str
        Causal Eq. 29 mode using alpha-only filtering plus beta reconstruction.
    """

    FILTER = auto()
    SMOOTH = auto()
    CAUSAL = auto()
    NOFILT = auto()


def _noise_moment(model) -> Array:
    """Decode transition-noise free parameters to moment form."""
    approx = model.approx
    return approx.canon_to_moment(approx.free_to_canon(model.noise))


def _prior_moment(model) -> Array:
    """Initial-state prior natural parameters in moment form."""
    return model.approx.natural_to_moment(model.prior_natural())


def _site_filter(
    model,
    key: Array,
    _t: Array,
    site_natural: Array,
    u: Array,
    c: Array,
):
    """
    Generic forward recursion over natural-parameter site updates in XFADS.

    Performs sequential Bayesian filtering to estimate latent states given
    observations. Uses variational inference with exponential family
    approximations and Monte Carlo sampling for intractable expectations.

    Parameters
    ----------
    model : XFADS
        The XFADS model containing dynamics and hyperparameters.
    key : Array
        JAX random number generator key for stochastic operations.
    _t : Array, shape (T,)
        Time steps for the sequence (unused in current implementation).
    site_natural : Array, shape (T, param_dim)
        Natural-parameter site updates used in the recursion.
    u : Array, shape (T, input_dim)
        External control/input signals.
    c : Array, shape (T, covariate_dim)
        Time-varying covariates.

    Returns
    -------
    nature_f : Array, shape (T, param_dim)
        Filtered natural parameters for each time step.
    moment_f : Array, shape (T, param_dim)
        Filtered moment parameters for each time step.
    moment_p : Array, shape (T, param_dim)
        Predicted moment parameters from dynamics.

    Notes
    -----
    The recursion follows:

    1. Prediction: p(z_t | y_{1:t-1}) from dynamics
    2. Update: p(z_t | y_{1:t}) ∝ p(z_t | y_{1:t-1}) p(y_t | z_t)

    Uses natural parameter representation for numerical stability. Per-step
    propagation keys are pre-split from ``key`` into ``T - 1`` subkeys so the
    scan and the parallel predictive-moment path consume the same key
    schedule.
    """
    approx = model.approx
    nature_p_1 = model.prior_natural()
    moment_p_1 = approx.natural_to_moment(nature_p_1)

    noise = _noise_moment(model)
    f = model.transition
    mc_size = model.conf.mc_size

    nature_f_1 = nature_p_1 + site_natural[0]

    def ff(nature_tm1, obs):
        key_t, site_t, u_tm1, c_tm1 = obs
        moment_tm1 = approx.natural_to_moment(nature_tm1)
        moment_p_t = expected_predictive_moment(
            key_t, moment_tm1, u_tm1, c_tm1, f, noise, approx, mc_size
        )
        nature_p_t = approx.moment_to_natural(moment_p_t)
        nature_t = nature_p_t + site_t
        return nature_t, (moment_p_t, nature_t)

    keys = jrnd.split(key, site_natural.shape[0] - 1)
    scan_body = eqx.filter_checkpoint(ff)
    _, (moment_p, nature_f) = scan(
        scan_body,
        init=nature_f_1,
        xs=(keys, site_natural[1:], u[:-1], c[:-1]),  # t = 2 ... T
    )
    nature_f = jnp.vstack((nature_f_1, nature_f))  # 1...T

    moment_f = jax.vmap(approx.natural_to_moment)(nature_f)
    moment_p = jnp.vstack((moment_p_1, moment_p))  # prediction of t=1 is the prior

    return nature_f, moment_f, moment_p


def filter(
    model,
    key: Array,
    _t: Array,
    alpha: Array,
    u: Array,
    c: Array,
):
    """
    Alpha-only filtering posterior recursion.

    This returns filtering natural/moment parameters, predictive moments,
    and three inference arrays; M-step policies derive statistics from them.
    """
    return _site_filter(model, key, _t, alpha, u, c)


def smooth(
    model,
    key: Array,
    _t: Array,
    alpha: Array,
    beta: Array,
    u: Array,
    c: Array,
):
    """
    Smoothing-side recursion using additive natural sites ``alpha + beta``.
    """
    return _site_filter(model, key, _t, alpha + beta, u, c)


def _parallel_predictive_moments(
    model,
    key: Array,
    moment: Array,
    u: Array,
    c: Array,
) -> Array:
    """Compute one-step predictive moments in parallel from posterior moments."""
    approx = model.approx
    noise = _noise_moment(model)
    step = partial(
        expected_predictive_moment,
        f=model.transition,
        noise=noise,
        approx=approx,
        mc_size=model.conf.mc_size,
    )
    keys = jrnd.split(key, moment.shape[0] - 1)
    moment_p_rest = jax.vmap(step)(keys, moment[:-1], u[:-1], c[:-1])
    moment_p_1 = _prior_moment(model)[None]
    return jnp.vstack((moment_p_1, moment_p_rest))


def causal(
    model,
    key: Array,
    _t: Array,
    alpha: Array,
    beta: Array,
    u: Array,
    c: Array,
):
    """
    Causal Eq. 29 inference path using the repository beta indexing convention.

    This mode computes causal filtering natural parameters ``check_lambda_t``
    from alpha-only updates, reconstructs smoothing natural parameters by
    adding strictly-future beta updates at the same code index:

    ``lambda_t = check_lambda_t + beta_t`` (paper ``beta_{t+1}``),

    and propagates predictive moments ``moment_p`` in parallel from the
    reconstructed smoothing posterior ``moment[:-1]`` so the ELBO KL term
    pairs ``moment[t]`` with the predictive distribution of ``moment[t-1]``.
    The filtering recursion and the parallel prediction both split the same
    base ``key`` into ``T - 1`` per-step keys, so when the approximation draws
    stochastic points (e.g. Monte Carlo with ``use_sigma_points=False``) each
    parallel step reuses the exact key consumed by filtering at that step.
    This common-random-number coupling makes zero-site causal predictive
    moments match the filtering predictions up to float32 ``vmap``-vs-``scan``
    reduction roundoff and makes the zero-beta posterior match the filter
    posterior exactly, instead of injecting independent sampling noise into
    the KL term.
    """
    check_nature, _, _ = filter(model, key, _t, alpha, u, c)
    nature = check_nature + beta
    moment = jax.vmap(model.approx.natural_to_moment)(nature)
    moment_p = _parallel_predictive_moments(model, key, moment, u, c)
    return nature, moment, moment_p


def nofilt(
    model,
    key: Array,
    _t: Array,
    alpha: Array,
    u: Array,
    c: Array,
):
    """Non-filter mode: posterior from encoder only, no filtering recursion.

    Posterior natural parameters are set directly by encoder output ``alpha``.
    Predictive moments are computed in parallel for ELBO KL terms.

    Returns the same three inference arrays as the filtering paths. M-step
    policies derive any statistics they need from these outputs.
    """
    nature = alpha
    moment = jax.vmap(model.approx.natural_to_moment)(nature)
    moment_p = _parallel_predictive_moments(model, key, moment, u, c)
    return nature, moment, moment_p
