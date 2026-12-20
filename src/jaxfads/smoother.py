"""
XFADS smoother module.

This module implements the main XFADS class that orchestrates the complete
variational inference pipeline for Bayesian state-space modeling. It combines
neural encoders, dynamics models, observation models, and filtering/smoothing
algorithms.
"""

from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import equinox as eqx
from gearax.modules import ConfModule, load_model, save_model
from jax import Array, vmap
from jax import numpy as jnp
from jax import random as jrnd
from omegaconf import DictConfig, OmegaConf

from . import (  # noqa: F401 — side-effect registers subclasses
    core,
    distributions,
    dynamics,
    encoders,
    integrators,
    observations,
)
from .base import Approx, Dynamics, Encoder, Integrator, MomentUnpackable, Observation
from .core import Mode
from .logging import get_logger
from .nn import DataMasker
from .util import vmap_with_key

logger = get_logger(__name__)


def _merge_subconf(base, overrides: dict[str, Any]) -> DictConfig:
    merged = OmegaConf.merge(base, overrides)
    assert isinstance(merged, DictConfig)
    return merged


class XFADS(ConfModule):
    """
    XFADS for Bayesian state-space modeling.

    XFADS implements variational inference for nonlinear dynamical systems using
    neural networks to parameterize variational distributions. It supports both
    forward filtering and bidirectional smoothing with various exponential family
    approximations.

    Parameters
    ----------
    conf : DictConfig
        Configuration object containing all model hyperparameters including:
        - state_dim: Dimensionality of latent state
        - observation_dim: Dimensionality of observations
        - mc_size: Number of Monte Carlo samples
        - approx: Exponential family approximation name (e.g. 'MVN')
        - approx_kwargs: Keyword arguments for approx instantiation
        - dynamics: Dynamics model type
        - integrator: Integrator type
        - obs_conf: Observation model config
        - mode: Inference mode ('filter', 'smooth', 'causal')

    Attributes
    ----------
    dynamics : Dynamics
        Dynamics model for latent evolution.
    integrator : Integrator
        Numerical integrator used to evolve latent state.
    observation : ObservationModel
        Observation model with likelihood and readout.
    alpha_encoder : AlphaEncoder
        Neural encoder for observation information updates.
    beta_encoder : BetaEncoder
        Neural encoder for temporal dependencies.
    masker : DataMasker
        Dropout masker for pseudo-observations during training.
    unconstrained_prior_natural : Array
        Free-form prior parameters (constrained to natural at inference).
    approx : Approx
        Static exponential-family approximation configuration.
    noise : Array
        Free-form process-noise parameters.

    Notes
    -----
    The model follows the state-space formulation:

    z_t = f(z_{t-1}, u_t, c_t) + ε_t    (dynamics)
    y_t = g(z_t, u_t, c_t) + δ_t        (observations)

    where z_t is the latent state, y_t are observations, u_t are controls,
    c_t are covariates, and ε_t, δ_t are noise terms.

    Examples
    --------
    >>> import jax.random as jrnd
    >>> from omegaconf import DictConfig
    >>>
    >>> conf = DictConfig({
    ...     'state_dim': 10,
    ...     'observation_dim': 50,
    ...     'mc_size': 100,
    ...     'approx': 'MVN',
    ...     'approx_kwargs': {},
    ...     'dynamics': 'OU',
    ...     'integrator': 'Euler',
    ...     'obs_conf': {
    ...         'model': 'GLM',
    ...         'likelihood': 'Poisson',
    ...         'cov': [1.0] * 50,
    ...         'norm_readout': False,
    ...     },
    ... })
    >>>
    >>> key = jrnd.key(42)
    >>> model = XFADS(conf, key)
    >>>
    >>> # Run inference
    >>> t = jnp.arange(100)
    >>> y = jrnd.normal(key, (32, 100, 50))  # batch x time x obs
    >>> u = jnp.zeros((32, 100, 1))         # controls
    >>> c = jnp.zeros((32, 100, 1))         # covariates
    >>>
    >>> natural, mean, prediction = model(t, y, u, c, key=key)
    """

    dynamics: Dynamics
    integrator: Integrator
    observation: Observation
    alpha_encoder: Callable
    beta_encoder: Callable | None
    masker: DataMasker
    unconstrained_prior_natural: Any
    approx: Approx = eqx.field(static=True)
    noise: Array

    def __init__(
        self, conf, key=None
    ):  # key unused; seed from conf for serializable reproducibility
        """
        Initialize XFADS model components.

        Parameters
        ----------
        conf : DictConfig
            Configuration object containing model hyperparameters.
        key : Array
            JAX random key for parameter initialization.

        Notes
        -----
        Initializes all neural networks, dynamics models, and observation models
        based on the provided configuration. This method is automatically called
        by the ConfModule framework.
        """
        self.conf = conf

        seed = self.conf.seed
        dropout = self.conf.dropout
        dynamics_name = self.conf.dynamics
        integrator_name = self.conf.integrator

        key = jrnd.key(seed)

        logger.info(
            "XFADS init: mode=%s approx=%s approx_kwargs=%s dynamics=%s integrator=%s observation_model=%s state_dim=%s obs_dim=%s mc_size=%s dropout=%s seed=%s",
            str(self.conf.mode),
            str(self.conf.approx),
            str(dict(self.conf.approx_kwargs)),
            str(dynamics_name),
            str(integrator_name),
            str(self.conf.obs_conf.model),
            str(self.conf.state_dim),
            str(self.conf.observation_dim),
            str(self.conf.mc_size),
            str(dropout),
            str(seed),
        )

        self.masker = DataMasker(dropout)

        # Sub-configs may omit duplicated dimension fields; inject the global
        # dimensions so submodules have a consistent view.
        dyn_conf = _merge_subconf(
            self.conf.dyn_conf,
            {
                "state_dim": self.conf.state_dim,
                "observation_dim": self.conf.observation_dim,
            },
        )

        key, ky = jrnd.split(key)
        self.dynamics = Dynamics.get_subclass(dynamics_name)(dyn_conf, key=ky)
        self.integrator = Integrator.get_subclass(integrator_name)(dyn_conf)
        self.dynamics.validate_integrator(self.integrator)

        approx_cls = Approx.get_subclass(self.conf.approx)
        approx_kwargs = dict(self.conf.approx_kwargs)
        approx_kwargs.setdefault("rank", self.conf.state_dim)
        approx = approx_cls(dim=self.conf.state_dim, **approx_kwargs)
        self.approx = approx

        prior_noise = self.dynamics.init_prior_and_noise(approx)
        if prior_noise is not None:
            prior_free, noise_free = prior_noise
        else:
            prior_free = approx.free_from_kw(scale=1.0)
            noise_free = approx.free_from_kw(scale=1.0)
        self.noise = noise_free

        obs_conf = _merge_subconf(
            self.conf.obs_conf,
            {
                "state_dim": self.conf.state_dim,
                "latent_dim": self.dynamics.latent_dim(),
                "observation_dim": self.conf.observation_dim,
            },
        )

        key, ky = jrnd.split(key)
        observation_model_cls = Observation.get_subclass(obs_conf.model)
        self.observation = observation_model_cls(obs_conf, key=ky)
        self.observation.validate_approx(self.approx)
        if (
            type(self.dynamics).state_to_latent is not Dynamics.state_to_latent
            and not self.observation.supports_moment_likelihood
        ):
            raise NotImplementedError(
                f"{type(self.dynamics).__name__} defines state_to_latent, which "
                f"requires {type(self.observation).__name__} to implement "
                "eloglik_moments(t, mean, cov, y)."
            )

        # Encoders are approx-agnostic; inject representation-level sizes.
        free_size = int(self.approx.free_size())
        param_size = int(self.approx.param_size())

        is_nofilt_mode = self.conf.mode == Mode.NOFILT
        enc_free_size = int(self.conf.state_dim) if is_nofilt_mode else free_size

        enc_conf = _merge_subconf(
            self.conf.enc_conf,
            {
                "observation_dim": self.conf.observation_dim,
                "state_dim": self.conf.state_dim,
                "param_size": param_size,
                "free_size": enc_free_size,
            },
        )

        key, ky = jrnd.split(key)
        encoder_name = enc_conf.get("alpha_encoder", "AlphaEncoder")
        encoder_cls = Encoder.get_subclass(encoder_name)
        self.alpha_encoder = encoder_cls(enc_conf, ky)

        if self.conf.mode in (Mode.NOFILT, Mode.FILTER):
            self.beta_encoder = None
        else:
            key, ky = jrnd.split(key)
            self.beta_encoder = encoders.BetaEncoder(enc_conf, ky)

        self.unconstrained_prior_natural = prior_free

    def frozen_paths(self) -> list[str]:
        """Return root-relative leaf paths owned as fixed by this model."""
        paths = [f"dynamics.{path}" for path in self.dynamics.frozen_paths()]
        if self.dynamics.fixed_prior:
            paths.extend(["noise", "unconstrained_prior_natural"])
        return paths

    def latent_moments(
        self, moment: Array, *, approx: Approx | None = None
    ) -> tuple[Array, Array]:
        """Unpack state-space ``moment`` and transform to latent ``(mean, cov)``."""
        target_approx = self.approx if approx is None else approx
        if not isinstance(target_approx, MomentUnpackable):
            raise NotImplementedError(
                f"{type(target_approx).__name__} does not support unpack(moment) -> (mean, cov)."
            )
        unpack = target_approx.unpack
        for _ in range(moment.ndim - 1):
            unpack = vmap(unpack)
        mean_z, cov_z = unpack(moment)
        return self.dynamics.state_to_latent(mean_z, cov_z)

    def eloglik(
        self,
        key: Array,
        t: Array,
        moment: Array,
        y: Array,
        approx: Approx,
        mc_size: int,
    ) -> Array:
        """Evaluate observation expected log-likelihood in latent space."""
        if self.observation.supports_moment_likelihood:
            mean_f, cov_f = self.latent_moments(moment, approx=approx)
            return self.observation.eloglik_moments(t, mean_f, cov_f, y)
        return self.observation.eloglik(key, t, moment, y, approx, mc_size)

    def transition(self, z: Array, u: Array, c: Array, *, key=None) -> Array:
        """One-step latent transition composed from dynamics and integrator."""
        return self.integrator.step(z, u, c, self.dynamics, key=key)

    def initialize(self, t, y, u, c):
        """
        Initialize model parameters based on data statistics.

        Parameters
        ----------
        t : Array, shape (N, T)
            Time steps for each sequence in the batch.
        y : Array, shape (N, T, D_obs)
            Observation sequences.
        u : Array, shape (N, T, D_u)
            Control input sequences.
        c : Array, shape (N, T, D_c)
            Covariate sequences.

        Returns
        -------
        XFADS
            Model instance with initialized parameters.

        Notes
        -----
        Delegates initialization to the observation model.
        """
        observation = self.observation.initialize(t, y, u, c)
        return eqx.tree_at(lambda m: m.observation, self, observation)

    @classmethod
    def load(cls, path: str | Path):
        """
        Load a trained XFADS model from disk.

        Parameters
        ----------
        path : str or Path
            Path to the saved model file.

        Returns
        -------
        XFADS
            Loaded model instance.
        """
        logger.info("XFADS load: path=%s", str(path))
        return load_model(path, cls)

    @classmethod
    def save(cls, model, path: str | Path):
        """
        Save a trained XFADS model to disk.

        Parameters
        ----------
        model : XFADS
            Model instance to save.
        path : str or Path
            Path where to save the model.
        """
        logger.info("XFADS save: path=%s", str(path))
        save_model(path, model)

    def prior_natural(self) -> Array:
        """
        Get the prior distribution in natural parameter form.

        Returns
        -------
        Array
            Prior natural parameters for the initial state distribution.

        Notes
        -----
        Applies constraints to ensure parameters are in valid range
        for the chosen exponential family approximation.
        """
        return self.approx.moment_to_natural(
            self.approx.canon_to_moment(
                self.approx.free_to_canon(self.unconstrained_prior_natural)
            )
        )

    def __call__(self, t, y, u, c, *, key) -> tuple[Array, Array, Array]:
        """
        Perform variational inference for state-space model.

        This is the main inference method that processes observation sequences
        through neural encoders and applies filtering/smoothing algorithms to
        estimate posterior distributions over latent states.

        Parameters
        ----------
        t : Array, shape (N, T)
            Time steps for each sequence in the batch. Each row is passed
            to the per-sequence filter/smoother after vmapping.
        y : Array, shape (N, T, D_obs)
            Observation sequences where N is batch size, T is sequence length,
            and D_obs is observation dimensionality.
        u : Array, shape (N, T, D_u)
            Control/input sequences.
        c : Array, shape (N, T, D_c)
            Covariate sequences.
        key : Array
            JAX random key for stochastic operations.

        Returns
        -------
        natural_params : Array, shape (N, T, param_dim)
            Natural parameters of posterior distributions over states.
        moment_params : Array, shape (N, T, param_dim)
            Moment parameters of posterior distributions over states.
        predictions : Array, shape (N, T, param_dim)
            Predicted moment parameters from dynamics model.
        M-step statistics are intentionally computed by trainer policies from
        these inference outputs; the model forward pass remains inference-only.

        Notes
        -----
        The inference pipeline consists of:

        1. **Encoding**: Neural networks convert observations to natural parameter
           updates (alpha encoder) and temporal dependencies (beta encoder).

        2. **Missing Value Handling**: Non-finite observations are treated as
           missing and their updates are zeroed out.

        3. **Pseudo-Observations**: During training, the masker applies dropout
           to create pseudo-missing observations for regularization.

        4. **Inference Mode**:
           - `FILTER`: forward filtering on alpha-only sites (`alpha`)
           - `SMOOTH`: forward filtering on additive sites (`alpha + beta`)
           - `CAUSAL`: alpha-only filtering then beta reconstruction

        The method handles batched sequences efficiently using JAX transformations
        and supports both training and inference modes.

        Examples
        --------
        >>> # Single sequence inference
        >>> t = jnp.arange(100)
        >>> y = jrnd.normal(key, (1, 100, 50))
        >>> u = jnp.zeros((1, 100, 5))
        >>> c = jnp.zeros((1, 100, 3))
        >>>
        >>> natural, moment, pred = model(t, y, u, c, key=key)
        >>>
        >>> # Batch inference
        >>> y_batch = jrnd.normal(key, (32, 100, 50))
        >>> u_batch = jnp.zeros((32, 100, 5))
        >>> c_batch = jnp.zeros((32, 100, 3))
        >>>
        >>> natural, moment, pred = model(t, y_batch, u_batch, c_batch, key=key)
        """
        approx = self.approx

        batch_free_to_natural = vmap(vmap(approx.free_to_natural))
        batch_alpha_encode = vmap_with_key(vmap_with_key(self.alpha_encoder))

        def batch_encode_alpha(y: Array, key) -> tuple[Array, Array]:
            # handling missing values
            mask_y = jnp.all(
                jnp.isfinite(y), axis=2, keepdims=True
            )  # nonfinite are missing values
            y_clean = jnp.where(mask_y, y, 0)

            key, alpha_key = jrnd.split(key)
            a_free = batch_alpha_encode(y_clean, key=alpha_key)
            a = batch_free_to_natural(a_free)
            a = jnp.where(mask_y, a, 0)  # missing values: no update

            key, mask_key = jrnd.split(key)
            mask_a = self.masker(y_clean, key=mask_key)
            a = jnp.where(mask_a, a, 0)  # pseudo missing values
            valid_a = mask_y & (mask_a > 0)
            return a, valid_a

        def batch_encode_beta(a: Array, valid_a: Array, key) -> Array:
            beta_encoder = self.beta_encoder
            if beta_encoder is None:
                raise ValueError("beta_encoder is required for smooth and causal modes")
            key, beta_key = jrnd.split(key)
            # Strictly future summary: encode a[:, 1:] in reverse so b[:, t]
            # depends only on a[:, t+1:T] and b[:, T-1] = 0 (paper Eq. 18 / 29).
            # When no valid observations exist strictly after t (e.g. trailing
            # NaN forecast/padding suffix), hold GRU state at h0 and force b = 0.
            has_future = (
                jnp.cumsum(valid_a[:, 1:][:, ::-1], axis=1)[:, ::-1] > 0
            )
            keys_beta = jrnd.split(beta_key, jnp.size(a, 0))
            b_free = vmap(beta_encoder)(a[:, 1:], has_future, key=keys_beta)
            b_future = batch_free_to_natural(b_free)
            b_future = jnp.where(has_future, b_future, 0)
            b = jnp.concatenate((b_future, jnp.zeros_like(a[:, :1])), axis=1)

            key, mask_key = jrnd.split(key)
            # DataMasker only uses shape[:2], so use alpha as mask reference.
            mask_b = self.masker(a, key=mask_key)
            b = jnp.where(mask_b, b, 0)
            return b

        alpha_key, beta_key, rest_key = jrnd.split(key, 3)
        keys = jrnd.split(rest_key, jnp.size(t, 0))

        match self.conf.mode:
            case Mode.FILTER:
                a, _ = batch_encode_alpha(y, alpha_key)
                smooth_batch = vmap(partial(core.filter, self))
                return smooth_batch(keys, t, a, u, c)
            case Mode.CAUSAL:
                a, valid_a = batch_encode_alpha(y, alpha_key)
                b = batch_encode_beta(a, valid_a, beta_key)
                smooth_batch = vmap(partial(core.causal, self))
                return smooth_batch(keys, t, a, b, u, c)
            case Mode.SMOOTH:
                a, valid_a = batch_encode_alpha(y, alpha_key)
                b = batch_encode_beta(a, valid_a, beta_key)
                smooth_batch = vmap(partial(core.smooth, self))
                return smooth_batch(keys, t, a, b, u, c)
            case Mode.NOFILT:
                if not isinstance(approx, MomentUnpackable):
                    raise NotImplementedError(
                        "NOFILT mode currently requires an Approx with pack() "
                        "(e.g. MVN)."
                    )
                mask_y = jnp.all(jnp.isfinite(y), axis=2, keepdims=True)
                y_clean = jnp.where(mask_y, y, 0)
                z_hat = batch_alpha_encode(y_clean, key=alpha_key)

                eps = float(self.conf.get("nofilt_eps", 1e-6))

                def _pack_point(z):
                    cov = eps * jnp.eye(self.conf.state_dim)
                    mom = approx.pack(z, cov)
                    return approx.moment_to_natural(mom)

                a_roll = vmap(vmap(_pack_point))(z_hat)
                prior_nat = self.prior_natural()
                a_roll = jnp.where(mask_y, a_roll, prior_nat)

                nofilt_batch = vmap(partial(core.nofilt, self))
                return nofilt_batch(keys, t, a_roll, u, c)
            case _:
                raise ValueError(
                    f"Unsupported mode: {self.conf.mode}. Expected one of "
                    f"{Mode.FILTER!s}, {Mode.SMOOTH!s}, {Mode.CAUSAL!s}, {Mode.NOFILT!s}."
                )
