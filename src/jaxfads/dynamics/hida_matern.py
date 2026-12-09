"""Fixed linear-Gaussian Hida–Matérn GP-LDS dynamics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import factorial, isfinite
from typing import ClassVar, NamedTuple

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
_MISSING = object()


def _get_conf(conf, name: str, *, required: bool = True):
    if hasattr(conf, name):
        return getattr(conf, name)
    if isinstance(conf, Mapping) and name in conf:
        return conf[name]
    if required:
        raise ValueError(f"HidaMatern requires dyn_conf.{name}.")
    return _MISSING


def _validate_float(value, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a finite scalar, got {value!r}")
    scalar = float(value)
    if not isfinite(scalar) or (positive and scalar <= 0.0):
        bound = "positive " if positive else ""
        raise ValueError(f"{name} must be a finite {bound}scalar, got {value!r}")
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


class _KernelSpec(NamedTuple):
    sigma: float
    rho: float
    omega: float
    order: int

    @property
    def block_dim(self) -> int:
        return (self.order + 1) * (1 if self.omega == 0.0 else 2)


def _parse_kernels(kernels_conf) -> tuple[_KernelSpec, ...]:
    kernels_raw = (
        OmegaConf.to_container(kernels_conf, resolve=True)
        if OmegaConf.is_config(kernels_conf)
        else kernels_conf
    )
    if not isinstance(kernels_raw, Sequence) or isinstance(kernels_raw, (str, bytes)):
        raise TypeError("HidaMatern requires dyn_conf.kernels to be a sequence.")
    if len(kernels_raw) == 0:
        raise ValueError("HidaMatern requires at least one kernel in dyn_conf.kernels.")

    parsed: list[_KernelSpec] = []
    for idx, spec in enumerate(kernels_raw):
        if not isinstance(spec, Mapping):
            raise TypeError(f"Kernel entry {idx} must be a mapping, got {spec!r}")
        unknown = set(spec) - _KERNEL_KEYS
        if unknown:
            raise ValueError(f"Kernel entry {idx} has unknown keys: {sorted(unknown)}")
        parsed.append(
            _KernelSpec(
                sigma=_validate_float(spec.get("sigma", 1.0), "sigma", positive=True),
                rho=_validate_float(spec.get("rho", 1.0), "rho", positive=True),
                omega=_validate_float(spec.get("omega", 0.0), "omega"),
                order=_validate_order(spec.get("order", 0)),
            )
        )
    return tuple(parsed)


def _unit_matern_state_covariance(
    order: int, tau: float, rho: float, omega: float
) -> np.ndarray:
    """Unit-variance complex state covariance block at lag ``tau`` in complex128."""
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
    return np.array(
        [
            [((-1) ** col) * derivs[row + col] for col in range(order + 1)]
            for row in range(order + 1)
        ],
        dtype=np.complex128,
    )


def _real_repr(mat: np.ndarray) -> np.ndarray:
    return np.block([[mat.real, -mat.imag], [mat.imag, mat.real]])


def _block_dynamics(
    kernel: _KernelSpec, dt: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return correlation-scaled real ``(Af, Qf, Q0)`` for one kernel block."""
    K0_raw = _unit_matern_state_covariance(kernel.order, 0.0, kernel.rho, kernel.omega)
    Kt_raw = _unit_matern_state_covariance(kernel.order, dt, kernel.rho, kernel.omega)
    state_scale = 1.0 / np.sqrt(np.real(np.diag(K0_raw)))
    K0 = state_scale[:, None] * K0_raw * state_scale[None, :]
    Kt = state_scale[:, None] * Kt_raw * state_scale[None, :]
    K0 = 0.5 * (K0 + K0.conj().T)

    K0_inv_KtH = np.linalg.solve(K0, Kt.conj().T)
    Af_c = K0_inv_KtH.conj().T
    Qf_c = K0 - Kt @ K0_inv_KtH

    if kernel.omega == 0.0:
        Af = Af_c.real
        Qf = 0.5 * (Qf_c.real + Qf_c.real.T)
        Q0 = 0.5 * (K0.real + K0.real.T)
    else:
        Af = _real_repr(Af_c)
        Qf_r = _real_repr(Qf_c)
        Q0_r = _real_repr(K0)
        Qf = 0.5 * (Qf_r + Qf_r.T)
        Q0 = 0.5 * (Q0_r + Q0_r.T)

    return Af, Qf, Q0


def _assemble_system(
    kernels: tuple[_KernelSpec, ...], dt: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble float64 block-diagonal ``(Af, Qf, Q0)`` for ``kernels``."""
    total_dim = sum(k.block_dim for k in kernels)
    Af = np.zeros((total_dim, total_dim), dtype=np.float64)
    Qf = np.zeros((total_dim, total_dim), dtype=np.float64)
    Q0 = np.zeros((total_dim, total_dim), dtype=np.float64)

    cursor = 0
    for kernel in kernels:
        af_k, qf_k, q0_k = _block_dynamics(kernel, dt)
        end = cursor + kernel.block_dim
        Af[cursor:end, cursor:end] = af_k
        Qf[cursor:end, cursor:end] = qf_k
        Q0[cursor:end, cursor:end] = q0_k
        cursor = end

    return Af, Qf, Q0


def _cov_to_free(approx: MVN, cov: Array) -> Array:
    d = cov.shape[-1]
    moment = approx.pack(jnp.zeros(d, dtype=cov.dtype), cov)
    return approx.canon_to_free(approx.moment_to_canon(moment))


class HidaMatern(Dynamics):
    """Fixed discrete-time Hida–Matérn GP-LDS prior with state-to-latent selection.

    Each kernel entry in ``dyn_conf.kernels`` specifies
    ``{sigma, rho, omega, order}`` with ``order in {0, 1, 2}`` and step size
    ``dyn_conf.dt``. Non-oscillatory kernels (``omega == 0``) use compact real
    state blocks of dimension ``order + 1``; oscillatory kernels
    (``omega != 0``) use real-embedded blocks of dimension ``2 * (order + 1)``.

    State dynamics ``(Af, Qf, Q0)`` live in correlation-scaled Markov state
    space (unit-diagonal ``Q0``). :meth:`state_to_latent` applies the
    non-trainable selection matrix ``M`` mapping state moments ``(mean_z, cov_z)``
    into the ``K``-dimensional GP latent space with marginal variance ``sigma_k**2``.
    """

    fixed_prior: ClassVar[bool] = True

    Af: Array
    _kernels: tuple[_KernelSpec, ...] = eqx.field(static=True)
    _dt: float = eqx.field(static=True)
    _offsets: tuple[int, ...] = eqx.field(static=True)
    _scales: tuple[float, ...] = eqx.field(static=True)

    def __init__(self, conf, key: Array):
        del key
        self.conf = conf
        dt = _validate_float(_get_conf(conf, "dt"), "dt", positive=True)
        kernels = _parse_kernels(_get_conf(conf, "kernels"))

        offsets: list[int] = []
        total_dim = 0
        for kernel in kernels:
            offsets.append(total_dim)
            total_dim += kernel.block_dim

        state_dim = _get_conf(conf, "state_dim", required=False)
        if state_dim is not _MISSING and int(state_dim) != total_dim:
            raise ValueError(
                f"HidaMatern state_dim mismatch: got state_dim={int(state_dim)}, "
                f"expected {total_dim} for configured kernels."
            )

        Af_np, _, _ = _assemble_system(kernels, dt)
        self.Af = jnp.asarray(Af_np, dtype=jnp.result_type(1.0))
        self._kernels = kernels
        self._dt = dt
        self._offsets = tuple(offsets)
        self._scales = tuple(k.sigma for k in kernels)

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

    def latent_dim(self) -> int:
        """Number of GP latent dimensions ``K``."""
        return len(self._offsets)

    def state_to_latent(self, mean: Array, cov: Array) -> tuple[Array, Array]:
        """Map Gaussian state moments ``(mean_z, cov_z)`` to latent ``(M m, M Σ M^T)``."""
        idx = jnp.asarray(self._offsets)
        scales = jnp.asarray(self._scales, dtype=mean.dtype)
        mean_f = mean[..., idx] * scales
        cov_f = cov[..., idx[:, None], idx[None, :]] * (
            scales[:, None] * scales[None, :]
        )
        return mean_f, cov_f

    def prior_and_noise_cov(self) -> tuple[Array, Array]:
        """Return correlation-scaled ``(Q0, Qf)`` covariances."""
        _, Qf_np, Q0_np = _assemble_system(self._kernels, self._dt)
        return (
            jnp.asarray(Q0_np, dtype=self.Af.dtype),
            jnp.asarray(Qf_np, dtype=self.Af.dtype),
        )

    def init_prior_and_noise(self, approx: Approx) -> tuple[Array, Array]:
        """Encode coupled ``(Q0, Qf)`` into free-form ``MVN`` parameters."""
        if not isinstance(approx, MVN):
            raise TypeError(
                f"HidaMatern requires approx='MVN', got {type(approx).__name__}."
            )
        if self.latent_dim() != self.Af.shape[0] and not approx.is_full:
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
