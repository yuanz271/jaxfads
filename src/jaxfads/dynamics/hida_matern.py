"""Fixed linear-Gaussian Hida–Matérn GP-LDS dynamics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import factorial, isfinite

import equinox as eqx
import jax
import numpy as np
from jax import Array
from jax import numpy as jnp
from omegaconf import OmegaConf

from ..base import Approx, Dynamics, Integrator
from ..distributions.mvn import MVN
from ..integrators import Identity as IdentityIntegrator

_SUPPORTED_ORDERS = (0, 1, 2)
_KERNEL_KEYS = frozenset({"sigma", "rho", "omega", "order"})


def _validate_positive_float(value, name: str) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a finite positive scalar, got {value!r}")
    scalar = float(value)
    if not isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be a finite positive scalar, got {value!r}")
    return scalar


def _validate_finite_float(value, name: str) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a finite scalar, got {value!r}")
    scalar = float(value)
    if not isfinite(scalar):
        raise ValueError(f"{name} must be a finite scalar, got {value!r}")
    return scalar


def _validate_order(value) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(
            f"Matérn order must be an integer in {_SUPPORTED_ORDERS}, got {value!r}"
        )
    order = int(value)
    if order not in _SUPPORTED_ORDERS:
        raise ValueError(
            f"Unsupported Matérn order {order}; supported orders are {_SUPPORTED_ORDERS}"
        )
    return order


def _parse_kernels(kernels_conf) -> list[tuple[float, float, float, int]]:
    if OmegaConf.is_config(kernels_conf):
        kernels_raw = OmegaConf.to_container(kernels_conf, resolve=True)
    else:
        kernels_raw = kernels_conf
    if not isinstance(kernels_raw, Sequence) or isinstance(kernels_raw, (str, bytes)):
        raise TypeError("HidaMatern requires dyn_conf.kernels to be a sequence.")
    if len(kernels_raw) == 0:
        raise ValueError("HidaMatern requires at least one kernel in dyn_conf.kernels.")

    parsed = []
    for idx, spec in enumerate(kernels_raw):
        if not isinstance(spec, Mapping):
            raise TypeError(f"Kernel entry {idx} must be a mapping, got {spec!r}")
        unknown = set(spec) - _KERNEL_KEYS
        if unknown:
            raise ValueError(f"Kernel entry {idx} has unknown keys: {sorted(unknown)}")
        sigma = _validate_positive_float(spec.get("sigma", 1.0), "sigma")
        rho = _validate_positive_float(spec.get("rho", 1.0), "rho")
        omega = _validate_finite_float(spec.get("omega", 0.0), "omega")
        order = _validate_order(spec.get("order", 0))
        parsed.append((sigma, rho, omega, order))
    return parsed


def _matern_state_covariance(
    order: int, tau: float, sigma: float, rho: float, omega: float
) -> np.ndarray:
    """Complex state covariance block at lag ``tau`` in float64/complex128."""
    d = abs(float(tau))
    prefactor = factorial(order) / factorial(2 * order)
    scale = np.sqrt(8 * order + 4) / rho
    coeffs = [
        prefactor
        * factorial(2 * order - power)
        / (factorial(order - power) * factorial(power))
        * (scale**power)
        for power in range(order + 1)
    ]

    def poly_deriv(derivative: int) -> float:
        return sum(
            coeff
            * factorial(power)
            / factorial(power - derivative)
            * (d ** (power - derivative))
            for power, coeff in enumerate(coeffs)
            if power >= derivative
        )

    lam = 1j * omega - np.sqrt(2 * order + 1) / rho
    exp_lam = np.exp(lam * d)
    derivs = [
        exp_lam
        * sum(
            (factorial(dv) / (factorial(r) * factorial(dv - r)))
            * (lam ** (dv - r))
            * poly_deriv(r)
            for r in range(min(dv, order) + 1)
        )
        for dv in range(2 * order + 1)
    ]
    return (sigma**2) * np.array(
        [
            [((-1) ** col) * derivs[row + col] for col in range(order + 1)]
            for row in range(order + 1)
        ],
        dtype=np.complex128,
    )


def _real_repr(mat: np.ndarray) -> np.ndarray:
    return np.block([[mat.real, -mat.imag], [mat.imag, mat.real]])


def _block_dynamics(
    sigma: float, rho: float, omega: float, order: int, dt: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return correlation-scaled real ``(Af, Qf, Q0)`` and amplitude scale."""
    K0_raw = _matern_state_covariance(order, 0.0, sigma, rho, omega)
    Kt_raw = _matern_state_covariance(order, dt, sigma, rho, omega)
    state_scale = 1.0 / np.sqrt(np.real(np.diag(K0_raw)))
    K0 = state_scale[:, None] * K0_raw * state_scale[None, :]
    Kt = state_scale[:, None] * Kt_raw * state_scale[None, :]
    K0 = 0.5 * (K0 + K0.conj().T)

    # K0 is Hermitian PD: solve(K0, Kt^H) = K0^{-1} Kt^H.
    K0_inv_KtH = np.linalg.solve(K0, Kt.conj().T)
    Af_c = K0_inv_KtH.conj().T
    Qf_c = K0 - Kt @ K0_inv_KtH

    if omega == 0.0:
        Af = Af_c.real
        Qf = 0.5 * (Qf_c.real + Qf_c.real.T)
        Q0 = 0.5 * (K0.real + K0.real.T)
    else:
        Af = _real_repr(Af_c)
        Qf_r = _real_repr(Qf_c)
        Q0_r = _real_repr(K0)
        Qf = 0.5 * (Qf_r + Qf_r.T)
        Q0 = 0.5 * (Q0_r + Q0_r.T)

    return Af, Qf, Q0, float(1.0 / state_scale[0])


def _assemble_hida_matern(
    kernels_conf, dt: float
) -> tuple[Array, Array, Array, tuple[int, ...], tuple[float, ...]]:
    """Assemble correlation-scaled block-diagonal ``(Af, Qf, Q0)`` and selection metadata."""
    dt = _validate_positive_float(dt, "dt")
    kernels = _parse_kernels(kernels_conf)
    blocks = [_block_dynamics(s, r, w, p, dt) for (s, r, w, p) in kernels]

    total_dim = sum(block[0].shape[0] for block in blocks)
    Af = np.zeros((total_dim, total_dim), dtype=np.float64)
    Qf = np.zeros((total_dim, total_dim), dtype=np.float64)
    Q0 = np.zeros((total_dim, total_dim), dtype=np.float64)
    offsets: list[int] = []
    scales: list[float] = []

    cursor = 0
    for af_k, qf_k, q0_k, scale_k in blocks:
        d_k = af_k.shape[0]
        end = cursor + d_k
        Af[cursor:end, cursor:end] = af_k
        Qf[cursor:end, cursor:end] = qf_k
        Q0[cursor:end, cursor:end] = q0_k
        offsets.append(cursor)
        scales.append(scale_k)
        cursor = end

    dtype = jnp.result_type(1.0)
    return (
        jnp.asarray(Af, dtype=dtype),
        jnp.asarray(Qf, dtype=dtype),
        jnp.asarray(Q0, dtype=dtype),
        tuple(offsets),
        tuple(scales),
    )


def _cov_to_free(approx: MVN, cov: Array) -> Array:
    d = cov.shape[-1]
    moment = approx.pack(jnp.zeros(d, dtype=cov.dtype), cov)
    return approx.canon_to_free(approx.moment_to_canon(moment))


class HidaMatern(Dynamics):
    """Fixed discrete-time Hida–Matérn GP-LDS prior with internal selection layer.

    Each kernel entry in ``dyn_conf.kernels`` specifies
    ``{sigma, rho, omega, order}`` with ``order in {0, 1, 2}`` and step size
    ``dyn_conf.dt``. Non-oscillatory kernels (``omega == 0``) use compact real
    blocks of dimension ``order + 1``; oscillatory kernels (``omega != 0``) use
    real-embedded blocks of dimension ``2 * (order + 1)``.

    State dynamics ``(Af, Qf, Q0)`` are stored in correlation-scaled form with
    unit-diagonal stationary covariance ``Q0``. The non-trainable selection
    layer ``M`` (mapping Markov state ``z`` to observed GP latents ``f = M z``
    with marginal variance ``sigma_k**2``) is applied in moment space via
    :meth:`project_moment`.
    """

    Af: Array
    _offsets: tuple[int, ...] = eqx.field(static=True)
    _scales: tuple[float, ...] = eqx.field(static=True)

    def __init__(self, conf, key: Array):
        del key
        self.conf = conf
        if not hasattr(conf, "dt") and not (isinstance(conf, Mapping) and "dt" in conf):
            raise ValueError("HidaMatern requires dyn_conf.dt.")
        if not hasattr(conf, "kernels") and not (
            isinstance(conf, Mapping) and "kernels" in conf
        ):
            raise ValueError("HidaMatern requires dyn_conf.kernels.")

        Af, _Qf, _Q0, offsets, scales = _assemble_hida_matern(conf.kernels, conf.dt)

        expected_dim = Af.shape[0]
        if hasattr(conf, "state_dim") or (
            isinstance(conf, Mapping) and "state_dim" in conf
        ):
            state_dim = int(conf.state_dim)
            if state_dim != expected_dim:
                raise ValueError(
                    f"HidaMatern state_dim mismatch: got state_dim={state_dim}, "
                    f"expected {expected_dim} for configured kernels."
                )

        self.Af = Af
        self._offsets = offsets
        self._scales = scales

    def eval(self, z: Array, u: Array, c: Array, *, key=None) -> Array:
        """One-step discrete-time linear transition ``z_{t+1} = A_f z_t``."""
        del u, c, key
        with jax.default_matmul_precision("highest"):
            return self.Af @ z

    def validate_integrator(self, integrator: Integrator) -> None:
        """Require the pass-through ``Identity`` integrator."""
        if not isinstance(integrator, IdentityIntegrator):
            raise TypeError(
                "HidaMatern performs exact discretization via dyn_conf.dt and "
                f"requires integrator='Identity', got {type(integrator).__name__}."
            )

    def obs_dim(self) -> int:
        """Number of observed GP latent dimensions ``K``."""
        return len(self._offsets)

    def obs_approx(self, approx: Approx) -> Approx:
        """Return an ``MVN`` over the ``K``-dimensional observed GP space."""
        if not isinstance(approx, MVN):
            raise TypeError(
                f"HidaMatern requires approx='MVN', got {type(approx).__name__}."
            )
        k = self.obs_dim()
        return MVN(dim=k, rank=0 if approx._layout.is_diag else k)

    def project_moment(self, moment: Array, approx: Approx) -> Array:
        """Push ``q(z_t)`` through selection layer ``M`` to ``q(M z_t)``."""
        obs_approx = self.obs_approx(approx)
        mean_z, cov_z = approx.unpack(moment)
        idx = jnp.asarray(self._offsets)
        scales = jnp.asarray(self._scales, dtype=mean_z.dtype)
        mean_f = scales * mean_z[idx]
        cov_f = cov_z[jnp.ix_(idx, idx)] * (scales[:, None] * scales[None, :])
        return obs_approx.pack(mean_f, cov_f)

    def prior_and_noise_cov(self) -> tuple[Array, Array]:
        """Return correlation-scaled ``(Q0, Qf)`` covariances."""
        _, Qf, Q0, _, _ = _assemble_hida_matern(self.conf.kernels, self.conf.dt)
        return Q0, Qf

    def init_prior_and_noise(self, approx: Approx) -> tuple[Array, Array]:
        """Encode coupled ``(Q0, Qf)`` into free-form ``MVN`` parameters."""
        if not isinstance(approx, MVN):
            raise TypeError(
                f"HidaMatern requires approx='MVN', got {type(approx).__name__}."
            )
        if self.obs_dim() != self.Af.shape[0] and not approx._layout.is_full:
            raise ValueError(
                "HidaMatern with auxiliary Markov states (order > 0 or omega != 0) "
                "requires full-covariance MVN (rank >= 1), not diagonal rank=0."
            )
        Q0, Qf = self.prior_and_noise_cov()
        return _cov_to_free(approx, Q0), _cov_to_free(approx, Qf)

    def frozen_paths(self) -> list[str]:
        """Fixed transition matrix leaf path relative to this dynamics module."""
        return ["Af"]


__all__ = ["HidaMatern"]
