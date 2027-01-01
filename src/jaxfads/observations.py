"""
Observation/emission models for XFADS.

This module implements concrete observation components that define the
relationship between latent states and observed data. Abstract interfaces
are defined in ``jaxfads.base``.
"""

from collections.abc import Callable
from typing import Any, Protocol

import equinox as eqx
import jax
from jax import Array
from jax import numpy as jnp
from jax import random as jrnd

from .base import Approx, Observation
from .constraints import _EPS, _MIN_VARIANCE, constrain_positive, unconstrain_positive
from .distributions.mvn import MVN
from .nn import StationaryLinear, VariantBiasLinear

_MAX_LOGRATE = 7.0
_NOISE_INIT_MODES = frozenset({"estimate", "configured"})


def quadratic_diag(C: Array, cov_z: Array) -> Array:
    """Compute diag(C @ Σ_z @ C.T) without materialising (D_obs, D_obs)."""
    with jax.default_matmul_precision("highest"):
        if cov_z.ndim == 1:
            return (C**2) @ cov_z
        d_obs, d_state = C.shape
        CC = C[:, :, None] * C[:, None, :]
        return (
            cov_z.reshape(*cov_z.shape[:-2], d_state * d_state)
            @ CC.reshape(d_obs, -1).T
        )


# ---------------------------------------------------------------------------
# Readout initializer registry
# ---------------------------------------------------------------------------

_READOUT_INIT: dict[str, Callable[[Array, Any, Any], tuple[Array | None, Array]]] = {}


def register_readout_init(name: str) -> Callable:
    """
    Register a readout initializer by name.

    The decorated function must have signature
    ``(y: Array, conf, likelihood=None) -> (C | None, bias)`` where *C* is
    the weight matrix (or ``None`` to leave weights unchanged), *bias* is
    the readout bias in observation space, and *likelihood* is the
    initialized likelihood instance. ``GLM.initialize`` maps both *weight*
    and *bias* through the likelihood's link (via ``likelihood.link_weight``
    and ``likelihood.link``) before setting them on the readout.

    Parameters
    ----------
    name : str
        Key used to look up the initializer from configuration
        (``obs_conf.readout_init``).

    Returns
    -------
    Callable
        Decorator that registers the function.

    Examples
    --------
    >>> @register_readout_init("pca")
    ... def _pca_init(y, conf, likelihood=None):
    ...     ...
    ...     return C_pca, mean_y
    """

    def decorator(fn: Callable) -> Callable:
        _READOUT_INIT[name] = fn
        return fn

    return decorator


def _masked_mean(
    x: Array, mask: Array, axis: int | tuple[int, ...] = (0, 1)
) -> tuple[Array, Array]:
    count = jnp.sum(mask, axis=axis)
    mean = jnp.sum(jnp.where(mask, x, 0.0), axis=axis) / jnp.maximum(count, 1)
    return mean, count


def _init_bias(y: Array, n_steps: int) -> Array:
    """Compute mean bias from observations, ignoring non-finite missing entries.

    Parameters
    ----------
    y : Array, shape (N, T, obs_dim)
        Observations.
    n_steps : int
        Number of time-variant bias steps.  When ``> 0`` a per-step
        mean is returned (for :class:`VariantBiasLinear`), falling back to
        the channel grand mean at steps with no finite observations; otherwise
        the grand mean is returned (for :class:`StationaryLinear`).
        When ``> 0``, ``y.shape[1]`` must equal ``n_steps``.

    Returns
    -------
    Array
        Bias of shape ``(obs_dim,)`` (stationary) or
        ``(T, obs_dim)`` (time-variant).
    """
    valid = jnp.isfinite(y)
    grand_mean, _ = _masked_mean(y, valid, axis=(0, 1))
    if n_steps > 0:
        step_mean, step_count = _masked_mean(y, valid, axis=0)
        return jnp.where(step_count > 0, step_mean, grand_mean[None, :])
    return grand_mean


def estimate_gaussian_obs_cov(y: Array) -> tuple[Array, Array]:
    """Estimate diagonal Gaussian observation noise variance directly from data.

    Uses a model-free lag-1/2 autocovariance nugget estimator for ``T >= 3``
    (extrapolating signal autocovariance linearly from lags 1 and 2 back to lag
    0), falling back to the Rice first-difference estimator when lag-2 pairs
    are unavailable. For ``T == 2`` it returns the Rice first-difference
    estimator directly. Non-finite missing entries are handled via masking.

    Parameters
    ----------
    y : Array, shape (N, T, obs_dim)
        Observation sequences.

    Returns
    -------
    r_est : Array, shape (obs_dim,)
        Estimated per-channel observation noise variances. Entries for
        unsupported channels are not guaranteed to be meaningful and must be
        ignored by callers.
    supported : Array, shape (obs_dim,), dtype bool
        Per-channel validity mask indicating whether at least one finite
        adjacent pair was available (the minimum requirement for the
        estimator). Channels with ``supported == False`` have no valid
        estimate and should retain their current variance.
    """
    valid = jnp.isfinite(y)
    y_safe = jnp.where(valid, y, 0.0)
    mean_y, _ = _masked_mean(y_safe, valid)
    yc = jnp.where(valid, y_safe - mean_y[None, None, :], 0.0)
    var_y, _ = _masked_mean(yc**2, valid)

    v1 = valid[:, :-1, :] & valid[:, 1:, :]
    r_diff, c1 = _masked_mean(0.5 * (y_safe[:, 1:, :] - y_safe[:, :-1, :]) ** 2, v1)
    supported = c1 > 0

    if y.shape[1] >= 3:
        g1, _ = _masked_mean(yc[:, :-1, :] * yc[:, 1:, :], v1)
        v2 = valid[:, :-2, :] & valid[:, 2:, :]
        g2, c2 = _masked_mean(yc[:, :-2, :] * yc[:, 2:, :], v2)
        sig_var = jnp.maximum(2.0 * g1 - g2, 0.0)
        r_nugget = jnp.clip(var_y - sig_var, 0.05 * r_diff, var_y)
        r_est = jnp.where(c2 > 0, r_nugget, r_diff)
    else:
        r_est = r_diff

    return r_est, supported


def _pairwise_sample_covariance(y_centered: Array) -> Array:
    """Pairwise-deletion sample covariance with overlap-specific means.

    Non-finite entries are treated as missing. Each pair of channels is
    centred by the mean over its finite overlap, and centered residual
    products are accumulated directly via a row-wise scan. This avoids
    subtracting large ``O(mean^2)`` second-moment terms and keeps extra
    memory at ``O(obs_dim^2)``.

    Pairwise deletion can produce an indefinite covariance matrix under
    uneven missingness; callers should handle negative eigenvalues.
    """
    y_flat = y_centered.reshape(-1, y_centered.shape[-1])
    valid = jnp.isfinite(y_flat)
    y_safe = jnp.where(valid, y_flat, 0.0)
    v = valid.astype(y_safe.dtype)
    pair_counts = v.T @ v
    # Pair-specific overlap means, indexed as mean_i[i, j] = mean of channel i
    # over rows where both i and j are finite, and mean_j = mean_i.T.
    overlap_sum_y = y_safe.T @ v
    safe_counts = jnp.maximum(pair_counts, 1.0)
    mean_i = overlap_sum_y / safe_counts
    mean_j = overlap_sum_y.T / safe_counts

    def _accumulate(acc, row):
        y_row, valid_row = row
        residual_i = y_row[:, None] - mean_i
        residual_j = y_row[None, :] - mean_j
        pair_valid = valid_row[:, None] & valid_row[None, :]
        return acc + jnp.where(pair_valid, residual_i * residual_j, 0.0), None

    centered_cross, _ = jax.lax.scan(
        _accumulate, jnp.zeros_like(mean_i), (y_safe, valid)
    )
    return jnp.where(
        pair_counts > 1,
        centered_cross / jnp.maximum(pair_counts - 1.0, 1.0),
        0.0,
    )


def _fa_weight(
    y_centered: Array, latent_dim: int, obs_noise_var: float | Array
) -> Array:
    """Estimate Factor Analysis loading matrix from centred data.

    Non-finite entries in ``y_centered`` are treated as missing. The sample
    covariance is estimated pairwise: each entry uses the finite overlap of
    its two channels, with its own overlap mean and count, so uneven missingness
    does not leak global centring into the covariance.

    Parameters
    ----------
    y_centered : Array, shape (N, T, obs_dim) or (N*T, obs_dim)
        Observations with bias removed.
    latent_dim : int
        Number of latent dimensions (columns of the loading matrix).
    obs_noise_var : float or Array
        Observation noise variance to subtract (scalar for isotropic noise, or
        shape ``(obs_dim,)`` for diagonal per-channel noise). Use ``0.0`` to
        degrade gracefully to PCA.

    Returns
    -------
    Array, shape (obs_dim, latent_dim)
        Loading matrix with sign disambiguation via skewness.
    """
    y_flat = y_centered.reshape(-1, y_centered.shape[-1])
    valid = jnp.isfinite(y_flat)
    y_safe = jnp.where(valid, y_flat, 0.0)
    cov_y = _pairwise_sample_covariance(y_centered)
    counts = jnp.sum(valid, axis=0)
    noise_arr = jnp.broadcast_to(
        jnp.asarray(obs_noise_var, dtype=cov_y.dtype), (cov_y.shape[0],)
    )
    noise_diag = jnp.where(counts > 1, noise_arr, 0.0)
    cov_signal = cov_y.at[jnp.diag_indices(cov_y.shape[0])].add(-noise_diag)

    eigvals, eigvecs = jnp.linalg.eigh(cov_signal)
    eigvals = eigvals[::-1]
    eigvecs = eigvecs[:, ::-1]

    top_vals = jnp.maximum(eigvals[:latent_dim], 0.0)
    C_fa = eigvecs[:, :latent_dim] * jnp.sqrt(top_vals)  # (obs_dim, latent_dim)

    # Sign disambiguation via skewness
    z_proj = y_safe @ C_fa
    signs = jnp.sign(jnp.sum(z_proj**3, axis=0))
    signs = jnp.where(signs == 0, 1.0, signs)
    return C_fa * signs


def _resolve_obs_noise_var(conf: Any, likelihood: Any = None) -> float | Array:
    """Resolve observation noise variance for readout initialization.

    Resolution chain:
    ``readout_init_conf.obs_noise_var`` → ``likelihood.cov()`` → ``conf.cov`` → ``0.0``.

    Parameters
    ----------
    conf : DictConfig
        Observation configuration.
    likelihood : Any, optional
        Initialized likelihood instance. When present and exposing ``cov()``,
        its estimated noise variance is preferred over ``conf.cov``.

    Returns
    -------
    float or Array
        Scalar or per-channel ``(obs_dim,)`` observation noise variance.
    """
    init_conf = conf.get("readout_init_conf", None)
    if init_conf is not None and init_conf.get("obs_noise_var", None) is not None:
        arr = jnp.asarray(init_conf.obs_noise_var)
        return float(arr) if arr.ndim == 0 else arr
    cov_fn = getattr(likelihood, "cov", None)
    if cov_fn is not None:
        return cov_fn()
    if conf.get("cov", None) is not None:
        arr = jnp.asarray(conf.cov)
        return float(arr) if arr.ndim == 0 else arr
    return 0.0


@register_readout_init("fa")
def _fa_init(y: Array, conf: Any, likelihood: Any = None) -> tuple[Array, Array]:
    """Factor Analysis readout initializer.

    Estimates the loading matrix *C* and bias *b* in two stages:

    1. **Bias** — per-step or grand mean of the observations.
    2. **Weight** — eigendecomposition of the signal covariance after
       subtracting isotropic or per-channel diagonal observation noise.

    The ``obs_noise_var`` is resolved via :func:`_resolve_obs_noise_var`.

    Parameters
    ----------
    y : Array, shape (N, T, obs_dim)
        Observations.
    conf : DictConfig
        Observation configuration (``obs_conf``).
    likelihood : Any, optional
        Initialized likelihood instance.

    Returns
    -------
    C : Array, shape (obs_dim, latent_dim)
        Factor Analysis loading matrix.
    bias : Array
        Mean observations — shape ``(obs_dim,)`` or ``(T, obs_dim)``.
    """
    bias = _init_bias(y, conf.get("n_steps", 0))
    y_centered = y - bias
    noise_var = _resolve_obs_noise_var(conf, likelihood)
    C = _fa_weight(y_centered, conf.latent_dim, noise_var)
    return C, bias


def make_readout(conf, key: Array) -> StationaryLinear | VariantBiasLinear:
    """
    Construct a readout module from observation configuration.

    Parameters
    ----------
    conf : DictConfig
        Observation configuration containing readout settings.
    key : Array
        PRNG key for parameter initialization.

    Returns
    -------
    StationaryLinear or VariantBiasLinear
        Readout module configured for stationary or time-varying biases.
    """
    n_steps = conf.get("n_steps", 0)
    if n_steps > 0:
        return VariantBiasLinear(
            conf.latent_dim,
            conf.observation_dim,
            n_steps,
            key=key,
            norm_readout=conf.norm_readout,
        )
    return StationaryLinear(
        conf.latent_dim,
        conf.observation_dim,
        key=key,
        norm_readout=conf.norm_readout,
    )


# ---------------------------------------------------------------------------
# Likelihood registry, protocol, and GLM orchestrator
# ---------------------------------------------------------------------------

_LIKELIHOODS: dict[str, Callable[..., Any]] = {}


def register_likelihood(name: str) -> Callable:
    """Register a GLM likelihood class or factory by config name."""

    def decorator(cls: Callable[..., Any]) -> Callable[..., Any]:
        _LIKELIHOODS[name] = cls
        return cls

    return decorator


class Likelihood(Protocol):
    """
    Protocol for observation/emission likelihoods in XFADS.

    Defines the interface for computing expected log-likelihoods of
    observations given latent state distributions.
    """

    @staticmethod
    def link(y: Array) -> Array:
        """
        Link function mapping observations to natural parameter space.

        Parameters
        ----------
        y : Array
            Values in observation space.

        Returns
        -------
        Array
            Transformed values in natural parameter space.
        """
        ...

    @staticmethod
    def link_weight(weight: Array, bias: Array) -> Array:
        """
        Map observation-space linear loadings into natural parameter space.

        Parameters
        ----------
        weight : Array, shape (obs_dim, latent_dim)
            Loading matrix estimated in observation-mean space.
        bias : Array, shape (obs_dim,) or (T, obs_dim)
            Baseline mean in observation space.

        Returns
        -------
        Array, shape (obs_dim, latent_dim)
            Loading matrix in natural parameter space.
        """
        ...

    def initialize(self, t: Array, y: Array, u: Array, c: Array) -> "Likelihood":
        """
        Initialize likelihood parameters from data statistics.

        Returns
        -------
        Likelihood
            Updated likelihood instance. Default implementation is a no-op.
        """
        ...

    def eloglik(
        self,
        key: Array,
        t: Array,
        moment: Array,
        y: Array,
        approx: Approx,
        mc_size: int,
        readout: Callable[..., Array],
    ) -> Array:
        """
        Compute expected log-likelihood of observations.
        """
        ...

    def eloglik_moments(
        self,
        t: Array,
        mean: Array,
        cov: Array,
        y: Array,
        readout: Callable[..., Array],
    ) -> Array:
        """
        Compute expected log-likelihood from latent-space ``(mean, cov)``.
        """
        ...


class GLM(Observation):
    """GLM observation model composed of a likelihood and readout.

    This wrapper owns the readout module and the likelihood, delegating
    expected log-likelihood computations and coordinating initialization.

    Notes
    -----
    The current analytic implementations of :meth:`Poisson.eloglik` and
    :meth:`Gaussian.eloglik` assume that the latent approximation can be
    unpacked into a mean and covariance via ``approx.unpack(moment)``.
    ``XFADS`` calls :meth:`validate_approx` at construction time for
    fail-fast validation.
    """

    readout: StationaryLinear | VariantBiasLinear
    likelihood: Any

    def __init__(self, conf, key: Array):
        self.conf = conf
        key, readout_key = jrnd.split(key)
        self.readout = make_readout(conf, readout_key)
        key, likelihood_key = jrnd.split(key)
        likelihood_name = conf.likelihood
        likelihood_cls = _LIKELIHOODS.get(likelihood_name)
        if likelihood_cls is None:
            raise ValueError(f"Unsupported observation likelihood '{likelihood_name}'.")
        self.likelihood = likelihood_cls(conf, key=likelihood_key)

    def validate_approx(self, approx: Approx) -> None:
        """Fail-fast validation that ``approx`` is an :class:`MVN` instance."""
        if not isinstance(approx, MVN):
            raise NotImplementedError(
                "GLM analytic eloglik currently supports only MVN approximations "
                "(requires approx.unpack(moment) -> (mean, cov))."
            )

    def eloglik(
        self,
        key: Array,
        t: Array,
        moment: Array,
        y: Array,
        approx: Approx,
        mc_size: int,
    ) -> Array:
        """
        Compute expected log-likelihood using the bound likelihood.

        Parameters
        ----------
        key : Array
            JAX PRNG key for stochastic computation (if needed).
        t : Array
            Time index for time-varying parameters.
        moment : Array
            Moment parameters of the latent state distribution q(z_t).
        y : Array
            Observed data at time t.
        approx : Approx
            Exponential family approximation instance defining q(z).
        mc_size : int
            Number of Monte Carlo samples (for stochastic approximations).

        Returns
        -------
        Array
            Expected log-likelihood E_{q(z_t)}[log p(y_t | z_t)].
        """
        return self.likelihood.eloglik(key, t, moment, y, approx, mc_size, self.readout)

    def eloglik_moments(self, t: Array, mean: Array, cov: Array, y: Array) -> Array:
        """Compute expected log-likelihood from latent-space ``(mean, cov)``."""
        return self.likelihood.eloglik_moments(t, mean, cov, y, self.readout)

    def set_readout(
        self, weight: Array | None = None, bias: Array | None = None
    ) -> "GLM":
        """
        Manually set readout weight and/or bias.

        Parameters
        ----------
        weight : Array or None, optional
            Weight matrix of shape (observation_dim, latent_dim).
            If ``None``, the weight is left unchanged.
        bias : Array or None, optional
            Bias vector of shape (observation_dim,) for
            :class:`StationaryLinear`, or (n_biases, observation_dim) for
            :class:`VariantBiasLinear`.  If ``None``, the bias is left
            unchanged.

        Returns
        -------
        GLM
            Updated observation model.
        """
        readout = self.readout
        if weight is not None:
            readout = readout.set_weight(weight)
        if bias is not None:
            readout = readout.set_bias(bias)
        return eqx.tree_at(lambda m: m.readout, self, readout)

    def initialize(self, t: Array, y: Array, u: Array, c: Array) -> "GLM":
        """
        Initialize likelihood and readout parameters from data statistics.

        The readout initialization strategy is controlled by the
        ``readout_init`` key in the observation configuration:

        - ``"fa"`` (default): Factor Analysis — estimates weight *C* and
          bias *b* from data covariance.
        - ``None``: skip readout initialization entirely.

        Custom initializers can be added via
        :func:`register_readout_init`.

        Parameters
        ----------
        t : Array
            Time steps for the sequences.
        y : Array
            Observation sequences, shape (N, T, obs_dim).
        u : Array
            Control input sequences.
        c : Array
            Covariate sequences.

        Returns
        -------
        GLM
            Updated observation model with initialized components.
        """
        likelihood = self.likelihood
        readout = self.readout

        # --- likelihood init (existing) ---------------------------------
        likelihood_initializer = getattr(likelihood, "initialize", None)
        if likelihood_initializer is not None:
            likelihood = likelihood_initializer(t, y, u, c)

        # --- readout init -----------------------------------------------
        init_name = self.conf.get("readout_init", "fa")

        if init_name is not None:
            if init_name not in _READOUT_INIT:
                raise ValueError(
                    f"Unknown readout_init '{init_name}'. "
                    f"Registered: {list(_READOUT_INIT)}."
                )
            init_fn = _READOUT_INIT[init_name]
            weight, bias = init_fn(y, self.conf, likelihood)

            if weight is not None:
                readout = readout.set_weight(likelihood.link_weight(weight, bias))
            readout = readout.set_bias(likelihood.link(bias))

        return eqx.tree_at(
            lambda model: (model.readout, model.likelihood),
            self,
            (readout, likelihood),
        )


__all__ = [
    "GLM",
    "Gaussian",
    "Likelihood",
    "Observation",
    "Poisson",
    "estimate_gaussian_obs_cov",
    "make_readout",
    "quadratic_diag",
    "register_likelihood",
    "register_readout_init",
]


# ---------------------------------------------------------------------------
# Concrete likelihoods
# ---------------------------------------------------------------------------


@register_likelihood("Poisson")
class Poisson(eqx.Module, strict=True):
    """
    Poisson observation model for count data in XFADS.

    Implements Poisson likelihood for discrete count observations with
    log-linear dependence on latent states. Suitable for neural spike
    counts, word counts, or other non-negative integer data.

    Parameters
    ----------
    conf : DictConfig
        Configuration containing:
        - observation_dim: Number of observed count variables
    key : Array
        Random key for parameter initialization (unused).

    Notes
    -----
    The Poisson model assumes:
    y_t | z_t ~ Poisson(λ_t)
    log(λ_t) = C z_t + b_t + δ_t

    where C is the readout matrix, b_t are (optional) time-varying biases,
    and δ_t accounts for uncertainty propagation from the latent state.
    """

    conf: Any = eqx.field(static=True)

    def __init__(self, conf, key):  # pyright: ignore[reportMissingSuperCall]
        self.conf = conf

    @staticmethod
    def link(y: Array) -> Array:
        """
        Log link function for Poisson observations.

        Parameters
        ----------
        y : Array
            Values in observation space (rates / counts).

        Returns
        -------
        Array
            Log-transformed values in natural parameter space.
        """
        return jnp.log(jnp.maximum(y, _EPS))

    @staticmethod
    def link_weight(weight: Array, bias: Array) -> Array:
        """Convert count-space loadings ``C`` to log-rate space ``C / rate``."""
        rate = jnp.mean(bias, axis=0) if bias.ndim == 2 else bias
        return weight / jnp.maximum(rate, _EPS)[:, None]

    def eloglik(
        self,
        key: Array,
        t: Array,
        moment: Array,
        y: Array,
        approx,
        mc_size: int,
        readout,
    ) -> Array:
        """
        Compute expected log-likelihood for Poisson observations.

        Parameters
        ----------
        key : Array
            Random key (unused in this implementation).
        t : Array
            Time index for time-varying parameters.
        moment : Array
            Moment parameters of latent state distribution q(z_t).
        y : Array, shape (observation_dim,)
            Observed count data.
        approx : Approx
            Exponential family approximation instance.
        mc_size : int
            Number of Monte Carlo samples (unused for analytic computation).
        readout : callable
            Readout module mapping latent states to log-rates.

        Returns
        -------
        Array
            Expected log-likelihood E_{q(z_t)}[log p(y_t | z_t)].

        Notes
        -----
        Computes the expectation analytically using the log-sum-exp identity:
        E[log p(y|z)] = Σ_i (y_i * η_i - λ_i)

        where η_i = E[C_i z] and λ_i = E[exp(C_i z + b_i)] with uncertainty
        correction for the exponential nonlinearity.
        """
        mean_z, cov_z = approx.unpack(moment)
        return self.eloglik_moments(t, mean_z, cov_z, y, readout)

    def eloglik_moments(
        self, t: Array, mean: Array, cov: Array, y: Array, readout
    ) -> Array:
        """Compute analytic Poisson expected log-likelihood from ``(mean, cov)``.

        Non-finite entries in ``y`` are treated as missing observations and
        omitted from the log-likelihood sum.
        """
        valid = jnp.isfinite(y)
        y_safe = jnp.where(valid, y, 0.0)
        eta = readout(t, mean)
        C = readout.weight
        cvc = quadratic_diag(C, cov)
        loglam = jnp.minimum(eta + 0.5 * cvc, _MAX_LOGRATE)
        lam = jnp.exp(loglam)
        return jnp.sum(jnp.where(valid, y_safe * eta - lam, 0.0))


@register_likelihood("Gaussian")
class Gaussian(eqx.Module, strict=True):
    """
    Diagonal Gaussian observation model for continuous data in XFADS.

    Implements Gaussian likelihood with diagonal observation noise for
    continuous-valued observations. Assumes independence between observation
    dimensions but allows uncertainty propagation from latent states.

    Parameters
    ----------
    conf : DictConfig
        Configuration containing:
        - observation_dim: Number of observed continuous variables
        - cov: Initial observation noise variance (scalar or length-1 array
          broadcast to ``observation_dim``, or per-channel vector)
        - noise_init: ``"estimate"`` (default, model-free data estimate) or
          ``"configured"`` (retain ``cov``)
    key : Array
        Random key for parameter initialization (unused).

    Attributes
    ----------
    unconstrained_cov : Array, shape (observation_dim,)
        Unconstrained observation noise parameters.

    Notes
    -----
    The Gaussian model assumes:
    y_t | z_t ~ N(μ_t, Σ_obs)
    μ_t = C z_t + b_t
    Σ_obs = diag(σ²_1, ..., σ²_d)

    where C is the readout matrix, b_t are (optional) time-varying biases,
    and σ²_i are observation noise variances.
    """

    unconstrained_cov: Array
    conf: Any = eqx.field(static=True)

    @staticmethod
    def _cov_to_free(cov: Array) -> Array:
        return unconstrain_positive(jnp.maximum(cov - _MIN_VARIANCE, _EPS))

    def _broadcast_cov(self, cov: Array) -> Array:
        return jnp.broadcast_to(jnp.asarray(cov), (self.conf.observation_dim,))

    def __init__(self, conf, key):  # pyright: ignore[reportMissingSuperCall]
        self.conf = conf
        noise_init = conf.get("noise_init", "estimate")
        if noise_init not in _NOISE_INIT_MODES:
            raise ValueError(
                f"Unknown noise_init '{noise_init}'. Expected one of "
                f"{sorted(_NOISE_INIT_MODES)}."
            )
        cov = self._broadcast_cov(conf.get("cov", jnp.ones(conf.observation_dim)))
        self.unconstrained_cov = self._cov_to_free(cov)

    @staticmethod
    def link(y: Array) -> Array:
        """
        Identity link function for Gaussian observations.

        Parameters
        ----------
        y : Array
            Values in observation space.

        Returns
        -------
        Array
            Same values (identity transform).
        """
        return y

    @staticmethod
    def link_weight(weight: Array, bias: Array) -> Array:
        """Identity link preserves observation-space linear loadings."""
        del bias
        return weight

    def with_cov(self, cov: Array) -> "Gaussian":
        """Return a copy with diagonal observation variance set to ``cov``."""
        cov = self._broadcast_cov(cov)
        return eqx.tree_at(
            lambda leaf: leaf.unconstrained_cov, self, self._cov_to_free(cov)
        )

    def initialize(self, t: Array, y: Array, u: Array, c: Array) -> "Gaussian":
        """Initialize diagonal observation noise from data or configuration.

        Controlled by ``obs_conf.noise_init``:

        - ``"estimate"`` (default): uses the model-free lag-1/2 nugget
          estimator (Rice first-difference fallback) on channels with at least
          one finite adjacent pair. Channels with no adjacent pairs retain
          their current covariance, leaving the raw free parameters untouched
          (this is the configured value on a fresh model).
        - ``"configured"``: resets the covariance to ``obs_conf.cov``.
        """
        del t, u, c
        if self.conf.get("noise_init", "estimate") == "configured":
            configured_cov = jnp.array(
                self.conf.get("cov", jnp.ones(self.conf.observation_dim))
            )
            return self.with_cov(configured_cov)
        if y.shape[1] < 2:
            return self
        r_est, supported = estimate_gaussian_obs_cov(y)
        free_est = self._cov_to_free(r_est)
        free_new = jnp.where(supported, free_est, self.unconstrained_cov)
        return eqx.tree_at(lambda leaf: leaf.unconstrained_cov, self, free_new)

    def cov(self):
        """
        Get the observation noise covariance.

        Returns
        -------
        Array, shape (observation_dim,)
            Diagonal observation noise variances.

        Notes
        -----
        Applies positive constraint, then adds ``_MIN_VARIANCE`` (always, a
        private float32-safety constant -- not a modeling choice) so the
        variance stays bounded away from zero for any ``unconstrained_cov``,
        including values that would otherwise underflow ``constrain_positive``
        to an exact ``0.0``.
        """
        return _MIN_VARIANCE + constrain_positive(self.unconstrained_cov)

    def eloglik(
        self,
        key: Array,
        t: Array,
        moment: Array,
        y: Array,
        approx,
        mc_size: int,
        readout,
    ) -> Array:
        """
        Compute expected log-likelihood for Gaussian observations.

        Parameters
        ----------
        key : Array
            Random key (unused in this implementation).
        t : Array
            Time index for time-varying parameters.
        moment : Array
            Moment parameters of latent state distribution q(z_t).
        y : Array, shape (observation_dim,)
            Observed continuous data.
        approx : Approx
            Exponential family approximation instance.
        mc_size : int
            Number of Monte Carlo samples (unused for analytic computation).
        readout : callable
            Readout module mapping latent states to observation means.

        Returns
        -------
        Array
            Expected log-likelihood E_{q(z_t)}[log p(y_t | z_t)].

        Notes
        -----
        Computes the exact expected log-likelihood analytically for a linear
        readout ``y | z ~ N(C z + b_t, diag(r))`` under ``z ~ N(m, Σ_z)``:

        ``E_{q(z)}[log p(y | z)] = -½ Σ_i [log(2π r_i) + ((y_i - (C m + b_t)_i)² + (C Σ_z Cᵀ)_{ii}) / r_i]``

        where the uncertainty term ``diag(C Σ_z Cᵀ)`` is computed via
        :func:`quadratic_diag` without materializing an ``(obs_dim, obs_dim)``
        covariance matrix. Non-finite entries in ``y`` are treated as missing
        observations and omitted from the sum.
        """
        mean_z, cov_z = approx.unpack(moment)
        return self.eloglik_moments(t, mean_z, cov_z, y, readout)

    def eloglik_moments(
        self, t: Array, mean: Array, cov: Array, y: Array, readout
    ) -> Array:
        """Compute exact analytic Gaussian ``E_q[log p(y | z)]`` from ``(mean, cov)``."""
        valid = jnp.isfinite(y)
        y_safe = jnp.where(valid, y, 0.0)
        mean_y = readout(t, mean)
        C = readout.weight  # (d, m): d = observation_dim, m = latent_dim
        r = self.cov()  # (d,)
        cvc = quadratic_diag(C, cov)  # (d,) = diag(C @ cov @ C.T)
        sq_err = (y_safe - mean_y) ** 2 + cvc
        per_dim = -0.5 * (jnp.log(2.0 * jnp.pi * r) + sq_err / r)
        return jnp.sum(jnp.where(valid, per_dim, 0.0))
