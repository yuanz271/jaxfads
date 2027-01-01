# XFADS Quickstart

This page gives a minimal end-to-end setup for model construction, training,
and inference.

## Minimal Configuration

```python
from omegaconf import OmegaConf
import jax.random as jr
import jax.numpy as jnp

from jaxfads import XFADS
from jaxfads.training import train

# Ensure built-in subclasses are imported/registered as needed.
from jaxfads.observations import GLM  # noqa: F401

conf = OmegaConf.create(
    {
        "mode": "smooth",  # "filter" | "smooth" | "causal" | "nofilt"
        "state_dim": 4,
        "observation_dim": 10,
        "seed": 0,
        "dropout": 0.0,
        "mc_size": 4,
        "approx": "MVN",
        "approx_kwargs": {},  # rank defaults to state_dim (full); use {"rank": r} for low-rank
        "dynamics": "OU",
        "integrator": "Euler",
        "dyn_conf": {
            "theta": 2.0,
            "dt": 0.05,
            "input_dim": 0,
            "context_dim": 0,
        },
        "enc_conf": {
            "width": 64,
            "depth": 1,
            "dropout": 0.0,
        },
        "obs_conf": {
            "model": "GLM",
            "likelihood": "Gaussian",
            "cov": [1.0] * 10,
            # Retain configured cov instead of estimating R from data.
            "noise_init": "configured",
            "norm_readout": False,
            "readout_init": "fa",
        },
    }
)

# Dummy data with no controls/covariates.
N, T, D_obs = 32, 100, 10
times = jnp.tile(jnp.arange(T)[None, :], (N, 1))
observations = jnp.zeros((N, T, D_obs))
controls = jnp.zeros((N, T, 0))
covariates = jnp.zeros((N, T, 0))
data = (times, observations, controls, covariates)

model = XFADS(conf, jr.key(0)).initialize(*data)

trainer_conf = OmegaConf.create(
    {
        "seed": 0,
        "learning_rate": 1e-3,
        "max_epoch": 50,
        "batch_size": 16,
        "model_transformations": [
            # Note: this M-step still updates R during training even with
            # noise_init="configured". To keep R fixed, omit this transform and
            # add "observation.likelihood.unconstrained_cov" to freeze_paths.
            {"name": "gaussian_observation"},
            {"name": "mvn_noise", "q_scale": 0.01, "q_prior_fraction": 0.0},
        ],
        "freeze_paths": [],
    }
)
# Minimal run trains on all data and returns the final-epoch model.
# For validation/checkpointing/early stopping, split the data and pass a
# `EpochHandler` as `on_epoch_end` (see Training Configuration).
trained = train(model, data, conf=trainer_conf)

natural_params, moment_params, predictions = trained(
    times, observations, controls, covariates, key=jr.key(1)
)
```

## Choosing Settings

| Topic | Option | Choose when |
|------|--------|-------------|
| `mode` | `filter` | Need alpha-only filtering natural parameters. |
| `mode` | `smooth` | Default offline smoothing-style inference (`alpha + beta`). |
| `mode` | `causal` | Need Eq. 29-style causal recursion with smoothing reconstruction. |
| `mode` | `nofilt` | Posterior set by custom encoder (e.g. pretrained DR); no filtering recursion. |
| `dynamics` | `Identity` | Need a null/random-walk dynamics prior `z_{t+1}=z_t+noise`. |
| `dynamics` | `HidaMatern` | Need a fixed linear-Gaussian Hida–Matérn GP-LDS prior (`integrator: Identity`). |
| `integrator` | `Identity` | Discrete-time or self-discretizing dynamics already returning `z_{t+1}`. |
| `integrator` | `Euler` | Continuous-time map, faster/rougher integration. |
| `integrator` | `RK4` | Continuous-time map, better local accuracy than Euler. |
| `approx` | `MVN` | Gaussian approximation. Use `approx_kwargs={"rank": r}` for low-rank. |

## Common Pitfalls

1. `Functional` import path must be importable:
   use `dyn_conf.fn_path="module:function"`.
1. If running a script directly, use `__main__:symbol_name` in `fn_path`.
1. `batch_size` must be divisible by the number of JAX devices.
1. The trainer does not split data; build `valid_data` yourself and pass a
   `EpochHandler` for validation/best tracking.
1. For trainable MLP dynamics, keep a bounded activation (`jax.nn.tanh`, the
   `make_mlp` default) and use `depth >= 2`; see
   [Designing Trainable Neural Dynamics](dynamics.md#designing-trainable-neural-dynamics).

## Next Docs

- [Dynamics (`Dynamics` + `Integrator`)](dynamics.md)
- [Training Configuration](training.md)
- [Algorithm Overview](algorithm.md)
- [Paper Parity Review](paper_parity_2403_01371.md)
- [PCA dynamics verification](../benchmarks/pca_dynamics_verification.md)
