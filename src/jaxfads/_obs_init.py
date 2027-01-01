"""Statistical initialization helpers for observation models.

This module contains the model-free Gaussian noise estimator, pairwise
covariance estimation, and the readout initializer registry used by
:class:`jaxfads.observations.GLM`.
"""

from collections.abc import Callable
from typing import Any

import jax
from jax import Array
from jax import numpy as jnp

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
    estimator directly. Non-finite missing entries are handled via masking, and
    only observations participating in at least one adjacent finite pair enter
    the centring and lag-covariance moments, so isolated finite values do not
    bias the estimate.

    Parameters
    ----------
    y : Array, shape (N, T, obs_dim)
        Observation sequences.

    Returns
    -------
    r_est : Array, shape (obs_dim,)
        Estimated per-channel observation noise variances. Entries for
        unsupported channels are not guaranteed to be meaningful and must be
        ignored by callers. For ``T < 2``, returns zeros.
    supported : Array, shape (obs_dim,), dtype bool
        Per-channel validity mask indicating whether at least one finite
        adjacent pair was available (the minimum requirement for the
        estimator). Channels with ``supported == False`` have no valid
        estimate and should retain their current variance.
    """
    valid = jnp.isfinite(y)
    y_safe = jnp.where(valid, y, 0.0)
    if y.shape[1] < 2:
        return (
            jnp.zeros(y.shape[-1], dtype=y.dtype),
            jnp.zeros(y.shape[-1], dtype=bool),
        )

    v1 = valid[:, :-1, :] & valid[:, 1:, :]
    adj = jnp.concatenate(
        [v1[:, :1, :], v1[:, :-1, :] | v1[:, 1:, :], v1[:, -1:, :]], axis=1
    )
    mean_y, _ = _masked_mean(y_safe, adj)
    yc = jnp.where(adj, y_safe - mean_y[None, None, :], 0.0)
    var_y, _ = _masked_mean(yc**2, adj)

    r_diff, c1 = _masked_mean(0.5 * (y_safe[:, 1:, :] - y_safe[:, :-1, :]) ** 2, v1)
    supported = c1 > 0

    if y.shape[1] >= 3:
        g1, _ = _masked_mean(yc[:, :-1, :] * yc[:, 1:, :], v1)
        v2 = adj[:, :-2, :] & adj[:, 2:, :]
        g2, c2 = _masked_mean(yc[:, :-2, :] * yc[:, 2:, :], v2)
        sig_var = jnp.maximum(2.0 * g1 - g2, 0.0)
        lo = jnp.minimum(0.05 * r_diff, var_y)
        r_nugget = jnp.clip(var_y - sig_var, lo, var_y)
        r_est = jnp.where(c2 > 0, r_nugget, r_diff)
    else:
        r_est = r_diff

    return r_est, supported


def _pairwise_sample_covariance(y_centered: Array) -> Array:
    """Pairwise-deletion sample covariance with overlap-specific means.

    Non-finite entries are treated as missing. Complete data use a fast
    centered matrix product. With missing entries, each pair of channels is
    centred by the mean over its finite overlap, and centered residual
    products are accumulated over fixed-size row chunks via a scan. This
    avoids subtracting large ``O(mean^2)`` second-moment terms and keeps
    extra memory at ``O(chunk_size * obs_dim^2)``.

    Pairwise deletion can produce an indefinite covariance matrix under
    uneven missingness; callers should handle negative eigenvalues.
    """
    y_flat = y_centered.reshape(-1, y_centered.shape[-1])
    valid = jnp.isfinite(y_flat)
    y_safe = jnp.where(valid, y_flat, 0.0)
    n, d = y_flat.shape

    def _complete_cov():
        if n <= 1:
            return jnp.zeros((d, d), dtype=y_flat.dtype)
        yc = y_flat - jnp.mean(y_flat, axis=0, keepdims=True)
        cov = (yc.T @ yc) / jnp.maximum(n - 1.0, 1.0)
        return 0.5 * (cov + cov.T)

    def _missing_cov():
        v = valid.astype(y_safe.dtype)
        pair_counts = v.T @ v
        # Pair-specific overlap means, indexed as mean_i[i, j] = mean of channel i
        # over rows where both i and j are finite, and mean_j = mean_i.T.
        overlap_sum_y = y_safe.T @ v
        safe_counts = jnp.maximum(pair_counts, 1.0)
        mean_i = overlap_sum_y / safe_counts
        mean_j = overlap_sum_y.T / safe_counts

        # Cap chunk_size so each (chunk_size, d, d) intermediate stays <= ~4 MB
        # in float32 even for high-dimensional recordings.
        chunk_size = max(1, min(64, (1 << 20) // max(d * d, 1)))
        n_chunks = max(1, -(-n // chunk_size))
        pad = n_chunks * chunk_size - n
        y_padded = jnp.pad(y_safe, ((0, pad), (0, 0)))
        valid_padded = jnp.pad(valid, ((0, pad), (0, 0)), constant_values=False)
        y_chunks = y_padded.reshape(n_chunks, chunk_size, d)
        valid_chunks = valid_padded.reshape(n_chunks, chunk_size, d)

        def _accumulate(acc, chunk):
            y_rows, valid_rows = chunk
            residual_i = y_rows[:, :, None] - mean_i[None, :, :]
            residual_j = y_rows[:, None, :] - mean_j[None, :, :]
            pair_valid = valid_rows[:, :, None] & valid_rows[:, None, :]
            return (
                acc
                + jnp.sum(jnp.where(pair_valid, residual_i * residual_j, 0.0), axis=0),
                None,
            )

        centered_cross, _ = jax.lax.scan(
            _accumulate, jnp.zeros_like(mean_i), (y_chunks, valid_chunks)
        )
        cov = jnp.where(
            pair_counts > 1,
            centered_cross / jnp.maximum(pair_counts - 1.0, 1.0),
            0.0,
        )
        return 0.5 * (cov + cov.T)

    return jax.lax.cond(jnp.all(valid), _complete_cov, _missing_cov)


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
        Loading matrix with sign disambiguation via skewness. When
        ``latent_dim > obs_dim``, only the top ``obs_dim`` components are
        estimated and the remaining columns are zero-padded.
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

    obs_dim = cov_signal.shape[0]
    n_components = min(latent_dim, obs_dim)
    top_vals = jnp.maximum(eigvals[:n_components], 0.0)
    C_fa = eigvecs[:, :n_components] * jnp.sqrt(top_vals)

    # Sign disambiguation via skewness
    z_proj = y_safe @ C_fa
    signs = jnp.sign(jnp.sum(z_proj**3, axis=0))
    signs = jnp.where(signs == 0, 1.0, signs)
    C_fa = C_fa * signs
    if latent_dim > obs_dim:
        C_fa = jnp.pad(C_fa, ((0, 0), (0, latent_dim - obs_dim)))
    return C_fa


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
