# Writing Custom Dynamics and Integrators

This guide explains how latent dynamics are defined in XFADS after the
`Dynamics + Integrator` refactor.

See also: [Quickstart](quickstart.md), [Training](training.md),
[Algorithm](algorithm.md).

## Overview

XFADS composes latent transition updates as:

```
z_{t+1} = Integrator(Dynamics, z_t, u_t, c_t)
```

- `Dynamics` defines the system map.
- `Integrator` defines how one-step updates are produced.
- Process noise is stored as the free-form `XFADS.noise` array; Q
  initialization and closed-form updates are trainer policy supplied by
  `MVNNoiseMstep`.

Choose the dynamics/integrator pair that matches your model: if your
`Dynamics.eval(...)` returns a derivative, use `Euler` or `RK4`; if it returns
the next state directly, use `Identity`.

## Minimal Dynamics Example

```python
from jaxfads.base import Dynamics


class MyDynamics(Dynamics):
    def __init__(self, conf, key):
        self.conf = conf

    def eval(self, z, u, c, *, key=None):
        return z
```

## Built-in Integrators

- `Identity` (pass-through integrator; ignores `dt`, used for discrete-time or self-discretizing dynamics)
- `Euler` (for derivative-returning dynamics, requires `dyn_conf.dt`)
- `RK4` (for derivative-returning dynamics, requires `dyn_conf.dt`)

## Built-in Dynamics

- `Identity`: pass-through dynamics map `z_{t+1} = z_t`
- `OU`: mean-reverting drift map `dz/dt = -theta * z`
- `Functional`: wraps a non-trainable callable
- `HidaMatern`: fixed discrete-time Hida–Matérn GP-LDS prior with internal selection layer

### `HidaMatern` (Fixed GP-LDS Prior)

`HidaMatern` parameterizes $K$ independent stationary Hida–Matérn Gaussian
process latents as a fixed linear-Gaussian Markov state-space model discretized
analytically at step `dyn_conf.dt`. It requires `integrator: Identity` and
`approx: MVN`.

Each entry in `dyn_conf.kernels` specifies `{sigma, rho, omega, order}`
(defaults: `sigma=1.0`, `rho=1.0`, `omega=0.0`, `order=0`, with
`order in {0, 1, 2}`). Non-oscillatory kernels (`omega == 0`) use compact real
blocks of dimension `order + 1`; oscillatory kernels (`omega != 0`) use
real-embedded blocks of dimension `2 * (order + 1)`. The top-level `state_dim`
must equal the sum of block dimensions `L`. When `L > K` (any kernel has
`order > 0` or `omega != 0`), full-covariance `MVN` (`rank >= 1`, including
low-rank encoders `rank = K`) is required; when `L == K`, diagonal `MVN`
(`rank = 0`) is also supported.

`XFADS` initializes `model.noise` ($Q_f$) and `model.unconstrained_prior_natural`
($Q_0$) from the correlation-scaled kernel prior and declares
`["dynamics.Af", "noise", "unconstrained_prior_natural"]` frozen via
`model.frozen_paths()`. Omit `mvn_noise` from `trainer_conf.model_transformations`
(the trainer rejects transforms that conflict with model-frozen paths).

Example:

```yaml
state_dim: 4  # order=1, omega=0 (dim 2) + order=0, omega=1.5 (dim 2)
approx: MVN
approx_kwargs: {rank: 2}
dynamics: HidaMatern
integrator: Identity

dyn_conf:
  dt: 0.04
  kernels:
    - {sigma: 1.0, rho: 0.5, omega: 0.0, order: 1}
    - {sigma: 1.0, rho: 0.8, omega: 1.5, order: 0}
  input_dim: 0
  context_dim: 0

trainer_conf:
  model_transformations:
    - name: gaussian_observation  # omit mvn_noise so Q_f stays fixed
```

Because `XFADS.__call__` returns posterior moments in the $L$-dimensional
Markov state space, extract the $K$-dimensional GP latent posterior `(mean_f, cov_f)`
via the dynamics selection layer:

```python
import jax

_, moment, _ = model(t, y, u, c, key=key)
obs_approx = model.dynamics.obs_approx(model.approx)
obs_moment = jax.vmap(
    jax.vmap(lambda m: model.dynamics.project_moment(m, model.approx))
)(moment)
mean_f, cov_f = jax.vmap(jax.vmap(obs_approx.unpack))(obs_moment)
```

For numerical conditioning under `MVN`'s `_EPS = 1e-6` floor, keep `sigma` near
$O(1)$ and let the observation readout absorb observation-space gains.

## Optional `Dynamics` Hooks

`Dynamics` defines optional default methods (no-ops / identity by default) for
self-contained state-space priors:

- `obs_dim() -> int | None`: observed latent dimension `K` exposed to the
  observation model (`None` uses `state_dim`).
- `obs_approx(approx) -> Approx`: `Approx` matching the projected latent space.
- `project_moment(moment, approx) -> Array`: maps state-space moments `q(z_t)`
  to observation-facing moments `q(M z_t)` while ELBO KL stays in full state space.
- `init_prior_and_noise(approx) -> tuple[Array, Array] | None`: coupled
  free-form `(prior, noise)` initialization.
- `validate_integrator(integrator) -> None`: fail-fast integrator compatibility check.
- `frozen_paths() -> list[str]`: receiver-relative leaf paths that remain frozen.

`Functional` only accepts:
- plain Python functions (including lambdas bound to module-level names)
- bound methods
- `functools.partial` of the above

It intentionally rejects arbitrary callable objects.
Set callable import path under `dyn_conf.fn_path` (`module:function`) and
optional kwargs under `dyn_conf.fn_kwargs`.
When running an example/script directly, use `__main__:symbol_name` for
`fn_path` (for example `__main__:vdp_dynamics`).

Example:

```yaml
dynamics: Functional
integrator: Identity
# Optional Q initialization/update: add a mvn_noise entry to
# trainer_conf.model_transformations.

dyn_conf:
  fn_path: my_pkg.my_maps:my_transition
  fn_kwargs: {gain: 1.0}
  input_dim: 0
  context_dim: 0
```

## Configuration Example (Continuous)

```yaml
dynamics: OU
integrator: Euler
# Optional Q initialization/update: add a mvn_noise entry to
# trainer_conf.model_transformations.

dyn_conf:
  theta: 2.0
  dt: 0.04
  input_dim: 0
  context_dim: 0
```

## Configuration Example (Identity / random-walk baseline)

```yaml
dynamics: Identity
integrator: Identity
# Optional Q initialization/update: add a mvn_noise entry to
# trainer_conf.model_transformations.

dyn_conf:
  input_dim: 0
  context_dim: 0
```

Use this as the weakest built-in dynamics prior when you want
`z_{t+1} \approx z_t + noise`.

## Configuration Example (Discrete custom map)

```yaml
dynamics: MyDynamics
integrator: Identity
# Optional Q initialization/update: add a mvn_noise entry to
# trainer_conf.model_transformations.

dyn_conf:
  input_dim: 0
  context_dim: 0
```

## Registration

Both `Dynamics` and `Integrator` subclasses are registered by class name.
Ensure custom modules are imported before constructing `XFADS`.
