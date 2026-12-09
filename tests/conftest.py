import jax
import pytest
from jax import Array
from jax import numpy as jnp
from jax import random as jr
from omegaconf import DictConfig, OmegaConf

from jaxfads.base import Approx
from jaxfads.distributions import MVN

_STATE_DIM = 2


def active_ulp() -> float:
    """Machine epsilon for the session's active default float dtype (f32 or f64)."""
    return float(jnp.finfo(jnp.result_type(1.0)).eps)


def device_batch_size(min_size: int = 2) -> int:
    """Smallest multiple of ``jax.device_count()`` that is at least ``min_size``."""
    n_devices = jax.device_count()
    return n_devices * ((min_size + n_devices - 1) // n_devices)


def make_model_conf(
    *,
    state_dim: int = _STATE_DIM,
    observation_dim: int = 6,
    mode: str = "smooth",
    dynamics: str = "Identity",
    integrator: str = "Identity",
    approx: str = "MVN",
    approx_kwargs: dict | None = None,
    likelihood: str = "Poisson",
    obs_cov: float | list[float] | None = None,
    readout_init: str | None = "fa",
    norm_readout: bool = False,
    mc_size: int = 1,
    seed: int = 0,
    dropout: float = 0.0,
    input_dim: int = 0,
    context_dim: int = 0,
    enc_width: int = 8,
    enc_depth: int = 1,
    dyn_conf: dict | None = None,
    enc_conf: dict | None = None,
    obs_conf: dict | None = None,
    **extra,
) -> DictConfig:
    """Build a minimal valid XFADS DictConfig for tests."""
    dyn = {"input_dim": input_dim, "context_dim": context_dim, **(dyn_conf or {})}
    enc = {
        "width": enc_width,
        "depth": enc_depth,
        "dropout": dropout,
        **(enc_conf or {}),
    }
    if obs_conf is not None and obs_conf.get("model", "GLM") != "GLM":
        obs = dict(obs_conf)
    else:
        obs = {
            "model": "GLM",
            "likelihood": likelihood,
            "norm_readout": norm_readout,
            "readout_init": readout_init,
        }
        if likelihood == "Gaussian":
            if obs_cov is None:
                obs["cov"] = [0.5] * observation_dim
            elif isinstance(obs_cov, (int, float)):
                obs["cov"] = [float(obs_cov)] * observation_dim
            else:
                obs["cov"] = list(obs_cov)
        if obs_conf is not None:
            obs.update(obs_conf)

    return OmegaConf.create({
        "mode": mode,
        "observation_dim": observation_dim,
        "state_dim": state_dim,
        "dynamics": dynamics,
        "integrator": integrator,
        "approx": approx,
        "approx_kwargs": dict(approx_kwargs or {}),
        "mc_size": mc_size,
        "seed": seed,
        "dropout": dropout,
        "dyn_conf": dyn,
        "enc_conf": enc,
        "obs_conf": obs,
        **extra,
    })


def make_sample_data(
    *,
    n_trials: int = 8,
    n_steps: int = 6,
    observation_dim: int = 6,
    input_dim: int = 0,
    context_dim: int = 0,
    likelihood: str = "Poisson",
    seed: int = 0,
) -> tuple[Array, Array, Array, Array]:
    """Generate a synthetic ``(times, observations, controls, contexts)`` tuple."""
    k_y, k_u = jr.split(jr.key(seed))
    times = jnp.broadcast_to(jnp.arange(n_steps), (n_trials, n_steps))
    if likelihood == "Poisson":
        observations = jr.poisson(
            k_y, jnp.ones((n_trials, n_steps, observation_dim))
        ).astype(jnp.result_type(1.0))
    else:
        observations = jr.normal(k_y, (n_trials, n_steps, observation_dim))
    controls = (
        jr.normal(k_u, (n_trials, n_steps, input_dim))
        if input_dim > 0
        else jnp.zeros((n_trials, n_steps, 0))
    )
    contexts = jnp.zeros((n_trials, n_steps, context_dim))
    return times, observations, controls, contexts


@pytest.fixture
def spec():
    """Shared test parameters for common model dimensions."""
    return {
        "observation_dim": 10,
        "state_dim": _STATE_DIM,
        "input_dim": 0,
        "width": 32,
        "depth": 2,
        "approx": "MVN",
        "approx_kwargs": {},
    }


@pytest.fixture
def diag():
    """MVN instance (full rank)."""
    return MVN(dim=_STATE_DIM, rank=_STATE_DIM)


def make_approx(dim: int, approx_name: str = "MVN", **kwargs) -> Approx:
    """Instantiate an Approx from name, dim, and kwargs."""
    cls = Approx.get_subclass(approx_name)
    kwargs.setdefault("rank", dim)
    return cls(dim=dim, **kwargs)
