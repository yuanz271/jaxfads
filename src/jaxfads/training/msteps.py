"""Concrete trainer-owned closed-form M-step transformations."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import equinox as eqx
import jax
from jax import numpy as jnp

from ..constraints import _EPS
from ..distributions.mvn import MVN
from ..observations import Gaussian, quadratic_diag
from .transforms import register_model_transformation


def _validate_update_rate(update_rate: float) -> float:
    if not isfinite(update_rate) or not 0.0 < update_rate <= 1.0:
        raise ValueError("update_rate must be finite and in (0, 1]")
    return float(update_rate)


def _ema(current, target, rate):
    return (1.0 - rate) * current + rate * target


def _project_psd(cov, floor):
    cov = 0.5 * (cov + jnp.swapaxes(cov, -1, -2))
    eigenvalues, eigenvectors = jnp.linalg.eigh(cov)
    scaled = eigenvectors * jnp.maximum(eigenvalues, floor)[..., None, :]
    return scaled @ jnp.swapaxes(eigenvectors, -1, -2)


def _exact_em_q_hat_diag(q_diag, residual, cov_t_diag, cov_pred_diag):
    # Enforce P_pred = Q + P_f with P_f >= 0 (guards against float32 unpack
    # cancellation when ||m_f||^2 >> Q) and use Q(1 - K_q) = K_q P_f.
    p_f_diag = jnp.maximum(cov_pred_diag - q_diag, 0.0)
    cov_pred_safe = jnp.maximum(q_diag + p_f_diag, _EPS)
    k_q = q_diag / cov_pred_safe
    e_tilde = k_q * residual
    raw_diag = e_tilde**2 + (k_q**2) * cov_t_diag + k_q * p_f_diag
    return jnp.mean(raw_diag, axis=(0, 1))


def _exact_em_q_hat_full(q, residual, cov_t, cov_pred):
    # Enforce P_pred = Q + P_f with P_f >= 0 (guards against float32 unpack
    # cancellation when ||m_f||^2 >> Q) and use Q - K_q Q = K_q P_f >= 0.
    p_f = _project_psd(cov_pred - q, 0.0)
    cov_pred_safe = q + p_f
    # Solve P_pred @ X = Q => K_q = Q @ P_pred^{-1} = X^T
    x = jnp.linalg.solve(cov_pred_safe, jnp.broadcast_to(q, cov_pred_safe.shape))
    k_q = jnp.swapaxes(x, -1, -2)
    e_tilde = jnp.einsum("...ij,...j->...i", k_q, residual)
    mean_term = jnp.einsum("...i,...j->...ij", e_tilde, e_tilde)
    cond_var = jnp.einsum("...ij,...jk,...lk->...il", k_q, cov_t, k_q) + jnp.einsum(
        "...ij,...jk->...ik", k_q, p_f
    )
    q_hat = jnp.mean(mean_term + cond_var, axis=(0, 1))
    return 0.5 * (q_hat + q_hat.T)


def gaussian_observation_stat(t, y, mean, cov, readout):
    mean_y = jax.vmap(jax.vmap(readout))(t, mean)
    residual_sq = (y - mean_y) ** 2
    propagated_var = quadratic_diag(readout.weight, cov)
    return residual_sq + propagated_var


@register_model_transformation("gaussian_observation")
@dataclass(frozen=True)
class GaussianObservationMstep:
    """Update diagonal Gaussian observation covariance from posterior moments."""

    update_rate: float = 1.0

    def __post_init__(self):
        _validate_update_rate(self.update_rate)

    def initialize(self, model, *, key):
        del key
        return model

    def __call__(self, model, batch, forward, *, key):
        del key
        t, y, _u, _c = batch
        _natural, moment, _predictive = forward
        observation = model.observation
        likelihood = observation.likelihood
        if not isinstance(likelihood, Gaussian):
            return model
        mean_f, cov_f = model.latent_moments(moment)
        stat = gaussian_observation_stat(t, y, mean_f, cov_f, observation.readout)
        valid = jnp.isfinite(y)
        sums = jnp.sum(jnp.where(valid, stat, 0), axis=(0, 1))
        counts = jnp.sum(valid, axis=(0, 1))
        r_current = likelihood.cov()
        r_target = jnp.where(counts > 0, sums / jnp.maximum(counts, 1), r_current)
        r_new = _ema(r_current, r_target, self.update_rate)
        new_likelihood = likelihood.with_cov(r_new)
        new_observation = eqx.tree_at(
            lambda leaf: leaf.likelihood, observation, new_likelihood
        )
        return eqx.tree_at(lambda leaf: leaf.observation, model, new_observation)

    def frozen_paths(self, model) -> list[str]:
        likelihood = getattr(model.observation, "likelihood", None)
        if not isinstance(likelihood, Gaussian):
            return []
        return ["observation.likelihood.unconstrained_cov"]


@register_model_transformation("mvn_noise")
@dataclass(frozen=True)
class MVNNoiseMstep:
    """Update process-noise covariance Q via the exact Gaussian EM/MM step.

    Given posterior moments ``(m_t, P_t)`` and predictive marginal moments
    ``(m_{f,t}, P_pred_t)`` with ``P_pred_t = P_{f,t} + Q``, computes the exact
    second moment of ``z_t - f(z_{t-1})`` under the Gaussian joint of
    ``(f(z_{t-1}), z_t)``:

        K_q = Q @ P_pred_t^{-1}
        e_t = K_q @ (m_t - m_{f,t})
        Q_hat = mean[ e_t e_t^T + K_q P_t K_q^T + (Q - K_q Q) ]

    which monotonically decreases ``mean KL(q(z_t) || p_Q(z_t))`` and matches
    its exact stationary points.
    """

    q_scale: float = 0.01
    q_prior_fraction: float = 0.0
    update_rate: float = 1.0

    def __post_init__(self):
        if self.q_scale <= 0 or not isfinite(self.q_scale):
            raise ValueError("q_scale must be finite and positive")
        if self.q_prior_fraction < 0 or not isfinite(self.q_prior_fraction):
            raise ValueError("q_prior_fraction must be finite and nonnegative")
        _validate_update_rate(self.update_rate)

    def initialize(self, model, *, key):
        del key
        approx = model.approx
        if not isinstance(approx, MVN):
            raise NotImplementedError(
                "MVNNoiseMstep requires model.approx to be an MVN instance"
            )
        free = approx.free_from_kw(scale=self.q_scale)
        return eqx.tree_at(lambda leaf: leaf.noise, model, free)

    def __call__(self, model, batch, forward, *, key):
        del batch, key
        approx = model.approx
        if not isinstance(approx, MVN):
            raise NotImplementedError(
                "MVNNoiseMstep requires model.approx to be an MVN instance"
            )
        _natural, moment, predictive_moment = forward
        unpack = jax.vmap(jax.vmap(approx.unpack))
        mean_t, cov_t = unpack(moment[:, 1:])
        mean_f, cov_pred = unpack(predictive_moment[:, 1:])
        q = approx.free_to_cov(model.noise)
        residual = mean_t - mean_f
        d = residual.shape[-1]

        if approx.is_diagonal:
            q_cur = jnp.diagonal(q)
            q_hat = _exact_em_q_hat_diag(
                q_cur,
                residual,
                jnp.diagonal(cov_t, axis1=-2, axis2=-1),
                jnp.diagonal(cov_pred, axis1=-2, axis2=-1),
            )
            prior = jnp.full((d,), self.q_scale, dtype=q_hat.dtype)
        else:
            q_cur = q
            q_hat = _exact_em_q_hat_full(q, residual, cov_t, cov_pred)
            prior = self.q_scale * jnp.eye(d, dtype=q_hat.dtype)

        target = (q_hat + self.q_prior_fraction * prior) / (1.0 + self.q_prior_fraction)
        cov = _ema(q_cur, target, self.update_rate)
        cov = (
            jnp.diag(jnp.maximum(cov, _EPS))
            if approx.is_diagonal
            else _project_psd(cov, _EPS)
        )

        free = approx.cov_to_free(cov)
        return eqx.tree_at(lambda leaf: leaf.noise, model, free)

    def frozen_paths(self, model) -> list[str]:
        if not isinstance(model.approx, MVN):
            raise NotImplementedError(
                "MVNNoiseMstep requires model.approx to be an MVN instance"
            )
        return ["noise"]
