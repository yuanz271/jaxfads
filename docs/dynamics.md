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
  `MVNNoiseMstep`, which is enabled by default in
  `trainer_conf.model_transformations` unless that list is overridden.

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
- `HidaMatern`: fixed discrete-time Hida–Matérn GP-LDS prior with state-to-latent selection

### `Functional`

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
# Q is managed by the default mvn_noise transform; override
# trainer_conf.model_transformations to opt out.

dyn_conf:
  fn_path: my_pkg.my_maps:my_transition
  fn_kwargs: {gain: 1.0}
  input_dim: 0
  context_dim: 0
```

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
`model.frozen_paths()`. The default `trainer_conf.model_transformations` includes
`mvn_noise`, which owns `noise` and is rejected by the trainer when it conflicts
with `model.frozen_paths()`. Override `model_transformations` explicitly without
`mvn_noise` (e.g. only `gaussian_observation`, or `[]`) so Q_f stays fixed.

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
    - name: gaussian_observation  # explicit list overrides default; Q_f stays fixed
```

Because `XFADS.__call__` returns posterior moments in the $L$-dimensional
Markov state space, extract the $K$-dimensional GP latent posterior `(mean_f, cov_f)`
directly via `model.latent_moments`:

```python
_, moment, _ = model(t, y, u, c, key=key)
mean_f, cov_f = model.latent_moments(moment)
```

## State, Latent, and Observation Spaces

XFADS separates three conceptual spaces:

- **State space (`state_dim = L`)**: Markovian hidden state $z_t$ evolved by
  `Dynamics` + `Integrator`, filtered by `_site_filter`, and scored by ELBO KL.
- **Latent space (`latent_dim = K`)**: interpretable factors $f_t = T(z_t)$
  produced by `Dynamics.state_to_latent` (identity by default: `latent_dim == state_dim`).
- **Observation space (`observation_dim = N`)**: measurements $y_t \mid f_t$
  read out from latent space by `Observation` (via `eloglik_moments` when
  `Observation.supports_moment_likelihood` is `True`).

`Dynamics` provides optional default hooks (identity / no-ops by default):

- `fixed_prior: ClassVar[bool] = False`: marks `noise` and
  `unconstrained_prior_natural` as model-owned fixed leaves.
- `latent_dim() -> int`: dimensionality $K$ exposed to the observation model
  (defaults to `state_dim`).
- `state_to_latent(mean, cov) -> tuple[Array, Array]`: maps Gaussian state
  moments `(mean_z, cov_z)` into latent space `(mean_f, cov_f)` (identity by default).
- `init_prior_and_noise(approx) -> tuple[Array, Array] | None`: coupled
  free-form `(prior, noise)` initialization.
- `validate_integrator(integrator) -> None`: fail-fast integrator compatibility check.
- `frozen_paths() -> list[str]`: receiver-relative leaf paths that remain frozen.

## Designing Trainable Neural Dynamics

XFADS intentionally leaves trainable neural dynamics to user code (via
`Dynamics` subclasses and `jaxfads.nn.make_mlp`). Because latent transitions
are applied recursively during both variational filtering and autonomous
rollouts, three architectural choices strongly affect stability and learned
vector-field quality:

1. **Prefer bounded activations (`jax.nn.tanh`) over unbounded ones (`swish`, `relu`).**
   `make_mlp` defaults to `jax.nn.tanh` for this reason. Unbounded,
   asymptotically linear activations (`swish`, `relu`) are risky for recursive
   dynamics: outside the compact data support, an MLP with an asymptotically
   linear activation behaves like
   $f_\theta(r\hat u) \approx r A(\hat u)\hat u$. Any extrapolated direction
   with a positive radial component causes exponential divergence in rollouts
   and inflates propagated sigma-point variance $P_f = \mathrm{Cov}(f(z))$
   whenever posterior uncertainty $P_t$ pushes sigma points off the attractor.
   With `jax.nn.tanh`, $f_\theta$ is globally bounded with vanishing
   tail Jacobian ($J_f(z) \to 0$), preventing finite-time blow-up and bounding
   sigma-point variance.
   - **Caveat (input scale):** `tanh` saturates if latent coordinates are large
     ($\|z\| \gg 1$). Standardize latents to $O(1)$—which `GLM.initialize` with
     `readout_init="fa"` provides automatically—or scale inputs inside the
     dynamics module.
   - **If you use an unbounded activation:** include explicit linear damping
     (e.g., $-\gamma z + g_\theta(z)$) so the vector field remains dissipative
     away from the data manifold.

2. **Use at least two hidden layers (`depth >= 2`) for nonlinear vector fields.**
   A single hidden layer ($f(z) = \sum_k w_{2,k}\tanh(w_{1,k}^\top z + b_{1,k}) + b_2$)
   is a sum of global 1-D ridge functions extending to $\pm\infty$ orthogonal to
   each $w_{1,k}$. Approximating localized 2-D/3-D structure—such as a limit
   cycle separating an unstable interior from a contracting exterior, or
   multiplicative terms like $z_1^2 z_2$—forces large canceling ridge weights
   that distort the flow field off the data manifold. This failure becomes
   especially visible once exact-EM `MVNNoiseMstep` shrinks $Q$ tightly around
   low-noise trajectories, making the dynamics precision penalty $Q^{-1}$ stiff.
   With `depth >= 2`, the second hidden layer composes half-planes into localized
   features with well-conditioned weights.

3. **Parameterize derivatives (`Euler`/`RK4`) or residuals rather than direct next-state maps.**
   Returning $\dot z = f_\theta(z)$ with `Euler`/`RK4` (or a discrete residual
   $z + g_\theta(z)$ with `Identity`) avoids spending network capacity learning
   the identity map and prevents saturating `tanh` from clamping the state range
   directly.

Minimal continuous-time MLP dynamics template:

```python
from jaxfads.base import Dynamics
from jaxfads.nn import make_mlp


class MLPDynamics(Dynamics):
    net: object

    def __init__(self, conf, key):
        self.conf = conf
        self.net = make_mlp(
            conf.state_dim,
            conf.state_dim,
            width=conf.width,
            depth=conf.depth,  # use depth >= 2 for nonlinear vector fields
            key=key,
        )

    def eval(self, z, u, c, *, key=None):
        del u, c, key
        return self.net(z)
```

## Configuration Example (Continuous)

```yaml
dynamics: OU
integrator: Euler
# Q is managed by the default mvn_noise transform; override
# trainer_conf.model_transformations to opt out.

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
# Q is managed by the default mvn_noise transform; override
# trainer_conf.model_transformations to opt out.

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
# Q is managed by the default mvn_noise transform; override
# trainer_conf.model_transformations to opt out.

dyn_conf:
  input_dim: 0
  context_dim: 0
```

## Registration

Both `Dynamics` and `Integrator` subclasses are registered by class name.
Ensure custom modules are imported before constructing `XFADS`.
