# Training Configuration

This guide explains how to configure and run XFADS training.

See also: [Quickstart](quickstart.md), [Dynamics](dynamics.md),
[Algorithm](algorithm.md), and [Reproducibility](reproducibility.md).

## Overview

Training maximises the Evidence Lower Bound (ELBO) over mini-batches using
Optax optimizers and multi-device data parallelism.
The trainer is a pure mechanism: it runs the full `max_epoch` and returns the
final-epoch model. Validation, checkpointing, best-model tracking, and early
stopping are epoch-level policy supplied via an `on_epoch_end` callback (see
[`EpochHandler`](#epoch-callbacks-and-the-epochhandler)); the caller owns the
train/validation split.

```python
from jaxfads.training import train

trained_model = train(model, train_data, conf=trainer_conf)
```

## Data Format

`train_data` (and any `valid_data`) is a 4-tuple of JAX arrays:

| Element | Shape | Description |
|---------|-------|-------------|
| `times` | `(N, T)` | Integer time indices |
| `observations` | `(N, T, D_obs)` | Observed data |
| `controls` | `(N, T, D_u)` | Control inputs (use `(N, T, 0)` if none) |
| `covariates` | `(N, T, D_c)` | Covariates (use `(N, T, 0)` if none) |

where `N` is the number of trials and `T` is the sequence length.

## Configuration Reference

Pass a `DictConfig` (or plain dict) as `conf`. Missing keys are filled from
`DEFAULT_TRAINER_CONFIG`.

| Key | Default | Description |
|-----|---------|-------------|
| `learning_rate` | `1e-3` | Adam learning rate |
| `max_epoch` | `50` | Number of training epochs (always run in full unless a callback stops early) |
| `batch_size` | `1` | Mini-batch size (must be divisible by device count) |
| `seed` | `0` | Random seed for shuffling |
| `kl_warmup_steps` | `0` | Linear KL weight ($\beta: 0 \to 1$) warm-up steps (`0` disables warm-up, i.e. $\beta = 1$) |
| `model_transformations` | R/Q built-ins | Ordered transform specifications; default entries are `gaussian_observation` and `mvn_noise` |
| `freeze_paths` | `[]` | Optional list of dot-separated model attribute paths to freeze (e.g. `["noise"]`) |

The default optimizer is **vanilla Adam** and `learning_rate` is its only
knob. It applies **no gradient clipping, no gradient noise, and no weight
decay** -- in a plugin framework the trainer cannot know which leaves are
weight matrices vs variances/biases, and clipping/noise can destabilize
sensitive objectives (e.g. chaotic dynamical-systems reconstruction), so the
default imposes no such policy. To add clipping, weight decay, gradient
noise, or a custom schedule, pass your own `optax` optimizer via
`train(..., optimizer=...)` (see below); `learning_rate` is then ignored, but
`freeze_paths` is still applied on top.

The default resolved configuration enables both built-in R/Q transforms in
order. Set `model_transformations: []` explicitly for optimizer-only
training. A model regularizer is **not** a config field; it is passed directly to
`train(..., regularizer=...)` (see below), because it is a Python callable and
the config is meant to stay serializable.

Validation, checkpointing, and early stopping are not training config; they are
handler concerns (see [`EpochHandler`](#epoch-callbacks-and-the-epochhandler)).

### Example

```python
from omegaconf import OmegaConf

trainer_conf = OmegaConf.create(
    dict(
        seed=42,
        learning_rate=5e-4,
        max_epoch=200,
        batch_size=64,
        model_transformations=[
            {"name": "gaussian_observation"},
            {"name": "mvn_noise", "q_scale": 0.01, "q_prior_fraction": 0.0},
        ],
    )
)
```

### Custom optimizer (e.g. masked weight decay)

The default optimizer applies no weight decay. To decay only the weight
matrices of your model (and not biases / variance-like free parameters), build
an `optax` optimizer with a model-derived mask and pass it to `train`:

```python
import jax, equinox as eqx, optax

# Decay only 2-D leaves (weight matrices); skip biases, scales, and the
# free-form covariance parameters (noise, unconstrained_prior_natural).
wd_mask = jax.tree.map(lambda p: eqx.is_inexact_array(p) and p.ndim >= 2, model)

optimizer = optax.chain(
    optax.clip_by_global_norm(5.0),
    optax.scale_by_adam(),
    optax.add_decayed_weights(1e-3, mask=wd_mask),
    optax.scale_by_learning_rate(1e-3),
)

train(model, data, conf=trainer_conf, optimizer=optimizer)
```

Any `optax` optimizer works, including **params-aware** ones that read the
current parameters at update time -- decoupled weight decay (`adamw`,
`add_decayed_weights`), trust-ratio methods (`lamb`, `lars`), and learning-rate-
free methods (`optax.contrib.prodigy`, `dadapt_adamw`). For example, a
learning-rate-free run (no LR to tune; recommended with a `1.0 -> 0` schedule):

```python
import optax

steps = max_epoch * steps_per_epoch
optimizer = optax.contrib.prodigy(
    learning_rate=optax.linear_schedule(1.0, 0.0, steps),  # 1.0 = base/max
    safeguard_warmup=True,
)
train(model, data, conf=trainer_conf, optimizer=optimizer)
```

### Freezing Parameters

Use `freeze_paths` to freeze arbitrary leaves declaratively in serialized
configs:

```python
trainer_conf = {
    # Override the default transform list so mvn_noise does not own `noise`.
    "model_transformations": [{"name": "gaussian_observation"}],
    "freeze_paths": ["noise"],  # freeze process noise
}
```

Because a transform's frozen paths may not overlap `conf.freeze_paths`,
freezing `"noise"` (or any transform-owned leaf) requires a
`model_transformations` list that omits the owning transform; the default
`mvn_noise` entry conflicts with `"noise"`, and the default `gaussian_observation`
entry conflicts with `"observation.likelihood.unconstrained_cov"`.

## Default Optimizer

The default optimizer is **vanilla Adam** -- `optax.adam(conf.learning_rate)`,
nothing more:

- **no gradient clipping**
- **no gradient noise**
- **no weight decay**

This is a deliberate "no policy" default. In a plugin framework the trainer
cannot know which leaves are weight matrices vs variances/biases (so it
imposes no weight decay), and gradient noise/clipping can destabilize
sensitive objectives -- e.g. chaotic dynamical-systems reconstruction, where
injected gradient noise prevented the model from settling onto the true
attractor. Anything beyond plain Adam is opt-in: build your own `optax`
optimizer and pass it via `optimizer=...` (e.g. add `optax.clip_by_global_norm`,
`optax.add_decayed_weights`, or `optax.add_noise` to a chain -- see the custom
optimizer example above).

## Scheduling a Model Attribute (`param_schedule`)

`on_epoch_end`, `regularizer`, and `optimizer` cover per-epoch policy,
additive loss terms, and the update rule. A fourth extension point,
`param_schedule`, drives an arbitrary **SGD-managed** model attribute through
a step-indexed schedule.

`param_schedule(model, step) -> model` is called at the **start of every
step**, before the loss/gradient computation, so the scheduled value is what
the loss is evaluated on and what persists in the returned model. It is a
general mechanism — the trainer only calls the function and does not
interpret what it changes.

Do **not** schedule `noise` while the configured `mvn_noise` transform is
selected. That transform owns Q and would overwrite a scheduled value. With
an explicit `model_transformations: []` configuration, Q is SGD-managed
and may be scheduled explicitly if the path is also frozen from optimizer
updates.

**`freeze_paths` is required, not optional, when using `param_schedule`.**
Without it, the optimizer's own gradient-based update (plus gradient noise
and Adam momentum) will perturb the scheduled attribute away from its target
value within the same step — the schedule and the optimizer fight each other.
Since `param_schedule` is an opaque callable, the trainer cannot detect which
paths it touches and enforce this automatically.

To write a custom schedule (e.g. for a different attribute or shape), the
pattern is:

```python
import equinox as eqx


def my_schedule(model, step):
    value = my_optax_schedule(step)
    return eqx.tree_at(lambda m: m.some_attribute, model, value)
```

**If the scheduled attribute is stored in a constrained/free-form
(unconstrained) parameterization**, anneal in its constrained space, not
its free-form space, and convert only as the last step. The free-form
encoding is typically nonlinear (e.g. a sqrt or inverse-softplus transform),
so interpolating free-form values directly traces a different, distorted path
through the intended constrained space.

## Post-optimizer transforms

Post-optimizer transforms are trainer-owned model transformations applied after
one optimizer update. Gaussian observation-noise and MVN process-noise updates
are the initial implementations; the interface is not limited to EM-style
M-steps.

### Training order

Each batch follows this order:

1. Run one model forward pass while evaluating the loss.
2. Differentiate the scalar loss and obtain optimizer gradients.
3. Apply the single Optax optimizer transformation.
4. Apply each `model_transformations` item in sequence.

The optimizer is typically gradient-based, but the contract does not require
that assumption. Transforms are model-level operations, not a second optimizer.

### Loss and forward contract

The differentiated function returns a scalar loss and the forward output as
auxiliary data:

```python
def loss_and_forward(model):
    forward = model(t, y, u, c, key=forward_key)
    loss = ...
    return loss, forward


(loss, forward), grads = eqx.filter_value_and_grad(
    loss_and_forward,
    has_aux=True,
)(model)
```

`grads` is the gradient of scalar `loss` only. The forward output is carried as
auxiliary data for the transforms. The model forward contract is exactly:

```python
natural, moment, predictive_moment = model(t, y, u, c, key=key)
```

Transforms consume these outputs and must not invoke the model themselves. No
fourth transition-statistic output or M-step-specific forward bundle is part
of the interface.

### Transform interface

A transform may initialize model state, update the post-optimizer model, and
declare model leaves that the optimizer must not update:

```python
class ModelTransformation(Protocol):
    def initialize(self, model, *, key): ...

    def __call__(self, model, batch, forward, *, key): ...

    def frozen_paths(self, model) -> list[str]: ...
```

`initialize()` runs for each selected transform before freeze-mask
construction and optimizer initialization. This ensures that optimizer state
is built from the actual initialized parameter arrays. `frozen_paths()`
returns fully qualified, root-relative paths such as `"noise"`; the trainer
combines these with `model.frozen_paths()` and `conf.freeze_paths`
(deduplicated). Before running any transform initializer, the trainer raises
`ValueError` if a transform's `frozen_paths(model)` overlaps `model.frozen_paths()`
(for example, pairing `mvn_noise` with a fixed-prior `HidaMatern` model),
overlaps `conf.freeze_paths`, or overlaps another active transform's
`frozen_paths(model)`. Overlap is exact matching or dot-prefix
containment (e.g. `"noise"` overlaps `"noise.sub"` and vice versa). Overlap
between `conf.freeze_paths` and `model.frozen_paths()` is allowed and simply
deduplicated.

An explicit `model_transformations: []` configuration performs ordinary
optimizer-managed training: there are no transform initializers,
transform-owned freeze paths, or post-optimizer model updates. Additional
serializable transforms can be registered by name via
`register_model_transformation` (`jaxfads.training`). The runtime
`model_transformations=()` argument is an additional custom-transform
extension and does not override configured built-ins.

### Gaussian observation-noise update

For a Gaussian-likelihood model, `GaussianObservationMstep` updates only the
diagonal observation covariance `R`. Using the latent-space posterior mean and
covariance `(mean_f, cov_f) = model.latent_moments(moment)`, readout `C`, and
finite observations `y`, it computes:

$$
R_d = \operatorname{mean}_{n,t}
\left[
(y_{n,t,d} - \mathbb{E}[C f_{n,t} + b_t]_d)^2
+ \operatorname{diag}\!\left(C\operatorname{Cov}(f_{n,t})C^\mathsf{T}\right)_d
\right].
$$

This is the exact closed-form M-step for the Gaussian expected log-likelihood
$\mathbb{E}_q[\log p(y \mid f)]$. The transform replaces
`observation.likelihood.unconstrained_cov` and declares that root-relative path
frozen from optimizer updates. It is a no-op for likelihood models without a
Gaussian covariance parameter. During every minibatch's existing pre-optimizer
ELBO forward pass, it derives the statistic from the same posterior moments and
applies it after the optimizer, without an extra inference pass.

#### Model-free initialization (`estimate_gaussian_obs_cov`, `Gaussian.initialize`)

**Issue and motivation.** Estimating $R$ exclusively from model residuals creates
a positive-feedback loop at initialization: before the encoder, readout, and
dynamics are trained, large reconstruction residuals inflate $R$, which lowers
observation precision $C^\mathsf{T} R^{-1} C$, weakens likelihood gradients on
the latent dynamics, and biases Factor Analysis readout initialization
($\operatorname{Cov}(y) - R$) when $R$ is miscalibrated. Because additive
Gaussian measurement noise is temporally white while the latent signal is
temporally correlated, diagonal $R$ can be identified directly from the lag
structure of $y$, independent of the dynamics and inference model.

**Model and assumptions.** Write each channel $d$ as
$y_{n,t,d} = s_{n,t,d} + \varepsilon_{n,t,d}$, where the signal
$s_{n,t,d} = (C f_{n,t} + b)_d$ has lag-$k$ autocovariance
$\gamma_d(k) = \operatorname{Cov}(s_{n,t,d}, s_{n,t+k,d})$ and the measurement
noise $\varepsilon_{n,t,d} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, R_d)$
is independent of $s$. Then the observed moments decompose as:

$$
\operatorname{Var}(y_{n,t,d}) = \gamma_d(0) + R_d,
\qquad
\gamma_{y,d}(k) := \operatorname{Cov}(y_{n,t,d}, y_{n,t+k,d}) = \gamma_d(k)
\quad (k \ge 1).
$$

**Derivation.**

1. *Rice first-difference estimator ($T = 2$ and no-lag-2 fallback):*

   $$
   R_d^{\text{diff}}
   := \frac{1}{2}\,\mathbb{E}\!\left[(y_{n,t+1,d} - y_{n,t,d})^2\right]
   = R_d + \big(\gamma_d(0) - \gamma_d(1)\big).
   $$

   This is returned directly when $T = 2$ or when no lag-2 pairs are
   available; it is not clipped to $\widehat{\operatorname{Var}}(y_d)$.
   The bias $\gamma_d(0) - \gamma_d(1)$ is non-negative and of order
   $O(\Delta t)$ for diffusions ($\gamma(k) = \sigma_s^2 e^{-\lambda k\Delta t}$)
   or $O(\Delta t^2)$ for $C^2$ flows ($\gamma(k) = \sigma_s^2(1 - \tfrac{1}{2}\omega^2 k^2\Delta t^2) + O(\Delta t^4)$).

2. *Lag-1/2 autocovariance nugget estimator ($T \ge 3$):* linearly extrapolating
   $\gamma_d(k)$ from lags $1$ and $2$ back to lag $0$ estimates the signal
   variance as

   $$
   \hat\gamma_d(0) = \max\!\big(2\hat\gamma_{y,d}(1) - \hat\gamma_{y,d}(2),\, 0\big),
   \qquad
   \hat R_d^{\text{nugget}} = \operatorname{clip}\!\Big(
     \widehat{\operatorname{Var}}(y_d) - \hat\gamma_d(0),\;
     \min\big(0.05\,R_d^{\text{diff}},\, \widehat{\operatorname{Var}}(y_d)\big),\;
     \widehat{\operatorname{Var}}(y_d)
   \Big).
   $$

   For diffusions, $2\gamma(1) - \gamma(2) = \sigma_s^2(1 - \lambda^2\Delta t^2) + O(\Delta t^3)$,
   canceling the $O(\Delta t)$ bias identically; for $C^2$ flows,
   $2\gamma(1) - \gamma(2) = \sigma_s^2(1 + \omega^2\Delta t^2) + O(\Delta t^4)$,
   leaving only an $O(\Delta t^2)$ error while the $0.05\,R_d^{\text{diff}}$
   floor prevents underflow when $R_d \ll \sigma_s^2\omega^2\Delta t^2$.

All empirical moments are accumulated over finite entries/pairs
(`jnp.isfinite`). Moreover, centring and variance use an
**adjacency-participation mask**: only observations belonging to at least one
finite adjacent pair enter the mean and $\widehat{\operatorname{Var}}(y_d)$,
and lag-2 pairs (`v2`) require both endpoints to be adjacency-supported. An
isolated finite observation (including a large outlier with no finite temporal
neighbour) therefore does not bias the estimate. The nugget clip uses the safe
lower bound $\min(0.05\,R_d^{\text{diff}}, \widehat{\operatorname{Var}}(y_d))$
so the floor can never exceed the upper bound. For $T < 2$,
`estimate_gaussian_obs_cov(y)` returns zero variances with an all-`False`
support mask. `estimate_gaussian_obs_cov(y)` returns both the variance
estimate and a per-channel `supported` mask: a channel is supported only when
it has at least one finite adjacent pair. Missing-lag-2 channels with adjacent
pairs use the Rice fallback above; channels with no adjacent pairs (including
$T < 2$, isolated observations, or only lag-2 pairs) are unsupported and
`Gaussian.initialize` retains their current covariance (the configured
`obs_conf.cov` value on a fresh model) rather than substituting a variance
fallback. Their raw `unconstrained_cov` parameters are left untouched.

**Initialization policy (`obs_conf.noise_init`).** `obs_conf.cov` may be a
scalar or length-1 value (broadcast to all channels) or a per-channel vector;
invalid lengths raise at Gaussian construction and `Gaussian.with_cov`. The
Gaussian likelihood exposes an explicit initialization policy:

- `"estimate"` (default): `Gaussian.initialize` runs the model-free estimator
  on supported channels and keeps the current covariance (configured on a
  fresh model) on unsupported channels.
- `"configured"`: `Gaussian.initialize` sets the covariance to
  `obs_conf.cov`, bypassing the model-free estimator entirely.

Any other value raises `ValueError` when the `Gaussian` likelihood is
constructed. Calling `model.initialize(*data)` reaches `GLM.initialize`, which
first calls the likelihood initializer (`Gaussian.initialize`) to resolve $R$
according to `noise_init`, and then runs the configured readout initializer.
The default `"fa"` initializer uses the resulting likelihood covariance by
default, subtracting its diagonal from the pairwise sample covariance
($\operatorname{Cov}_{\text{signal}} = \operatorname{Cov}(y) - \operatorname{diag}(R)$, with pairwise overlap
means/counts under missingness; pairwise-deletion covariance can be indefinite,
and negative eigenvalues are clipped to zero when forming the FA loading
matrix). When `latent_dim > observation_dim`, the `"fa"` initializer estimates
only the top `min(latent_dim, observation_dim)` components from the
`observation_dim × observation_dim` covariance and zero-pads the remaining
loading columns, so the returned weight always has shape
`(observation_dim, latent_dim)`. `obs_conf.readout_init_conf.obs_noise_var`
still explicitly overrides the noise variance subtracted during `"fa"` loading
estimation. Thus `noise_init="configured"` aligns both the Gaussian likelihood
and the FA readout to the configured $R$ without manual parameter surgery.

`obs_conf.readout_init_conf.obs_noise_var` is **not** the Gaussian likelihood
covariance. It only sets the noise variance subtracted during `"fa"` readout
initialization; it does not set $R$.

**Lifecycle and training freezes.** `noise_init` controls only
`model.initialize`. The default trainer configuration includes
`{"name": "gaussian_observation"}`, which runs the closed-form M-step after
each optimizer update and overwrites
`observation.likelihood.unconstrained_cov`; it also declares that path frozen
from the optimizer. Therefore, to keep the initialized or configured $R$ fixed
throughout training, set `model_transformations` explicitly without
`gaussian_observation` (for example `[]` or only `mvn_noise`) and add
`"observation.likelihood.unconstrained_cov"` to `freeze_paths` (otherwise the
optimizer may update it by gradients). With `gaussian_observation` enabled,
each training step overwrites $R$ with the M-step in the previous section
regardless of the `noise_init` policy.

**Caveats.** The estimator assumes temporally white measurement noise, a
slowly varying mean, and sufficiently fine sampling ($\omega\Delta t \ll 1$).
Temporally correlated sensor noise appears in $\hat\gamma_{y,d}(1), \hat\gamma_{y,d}(2)$
and is attributed to signal rather than $R$, while abrupt step jumps in a
time-varying mean (`n_steps > 0`) are attributed to $R$. In those cases, use
`obs_conf.noise_init="configured"` to retain the configured covariance (or
install one explicitly via `Gaussian.with_cov`), freeze it if it should not
be updated, and optionally pass `readout_init_conf.obs_noise_var` to control
the noise subtracted by the FA readout initializer.

### MVN process-noise update

The transition/process-noise covariance `Q` (`model.noise`) is controlled by
an ordered serializable transform specification. Include a `mvn_noise` entry
with `q_scale` and `q_prior_fraction`; the trainer resolves it before freeze-mask
and optimizer-state creation. Its initializer sets:

$$
Q_{\mathrm{prior}} = Q_{\mathrm{init}} = q_{\mathrm{scale}} I.
$$

#### Issue and motivation

Let $u_t := \mathcal{T}(z_{t-1})$ denote the noise-free one-step transition
output (integrator applied to dynamics) with moments $m_{f,t} = \mathbb{E}[u_t]$
and $P_{f,t} = \operatorname{Cov}(u_t)$ under $q(z_{t-1})$, predictive marginal
$\bar p_Q(z_t) = \mathcal{N}(m_{f,t}, \bar P_t)$ with $\bar P_t = P_{f,t} + Q$,
posterior $q(z_t) = \mathcal{N}(m_t, P_t)$, and residual $r_t = m_t - m_{f,t}$.
The expected squared transition disturbance is

$$
\mathbb{E}_q\!\left[(z_t - u_t)(z_t - u_t)^\mathsf{T}\right]
= r_t r_t^\mathsf{T} + P_t + P_{f,t} - 2\operatorname{sym}\!\big(\operatorname{Cov}_q(z_t, u_t)\big).
$$

Dropping the lag-1 cross-covariance term $-2\operatorname{sym}(\operatorname{Cov}_q(z_t, u_t))$
reduces the statistic to the upper bound $r_t r_t^\mathsf{T} + P_t + P_{f,t}$,
which inflates $Q$ by $O((P_t + P_{f,t})/Q)$ even at the exact generative
model. This update is non-monotone in the ELBO and drives a positive-feedback
loop in which inflated $Q$ suppresses dynamics gradients, collapsing nonlinear
flows toward fixed points.

#### Derivation of the exact Gaussian EM/MM update

Prior to applying the time-$t$ natural site $s_t$, the Gaussian moment-matched
joint distribution of $(u_t, z_t)$ is

$$
\begin{pmatrix} u_t \\ z_t \end{pmatrix}
\sim
\mathcal{N}\!\left(
  \begin{pmatrix} m_{f,t} \\ m_{f,t} \end{pmatrix},
  \begin{pmatrix} P_{f,t} & P_{f,t} \\ P_{f,t} & \bar P_t \end{pmatrix}
\right),
\qquad
\bar P_t = P_{f,t} + Q.
$$

Because the site factor $\exp(T(z_t)^\mathsf{T} s_t)$ depends only on $z_t$,
conditioning on $s_t$ replaces the $z_t$-marginal by $q(z_t) = \mathcal{N}(m_t, P_t)$
while leaving the conditional distribution $p(u_t \mid z_t)$ unchanged:

$$
u_t \mid z_t \sim \mathcal{N}\!\Big(
  m_{f,t} + P_{f,t}\bar P_t^{-1}(z_t - m_{f,t}),\;
  P_{f,t} - P_{f,t}\bar P_t^{-1} P_{f,t}
\Big).
$$

Setting $K_{q,t} := Q\bar P_t^{-1} = I - P_{f,t}\bar P_t^{-1}$ and noting that
$P_{f,t} - P_{f,t}\bar P_t^{-1} P_{f,t} = P_{f,t}\bar P_t^{-1} Q = Q - K_{q,t} Q$,
the conditional distribution of the transition disturbance $w_t = z_t - u_t$
given $z_t$ is

$$
w_t \mid z_t \sim \mathcal{N}\!\big(K_{q,t}(z_t - m_{f,t}),\; Q - K_{q,t} Q\big).
$$

Integrating over $z_t \sim \mathcal{N}(m_t, P_t)$ via the law of total second
moment yields the exact M-step using only `(moment, predictive_moment, Q)` (no
extra inference outputs):

$$
K_{q,t} = Q \bar P_t^{-1},
\qquad
\tilde e_t = K_{q,t}(m_t - m_{f,t}),
$$

$$
\widehat Q
= \operatorname{mean}_{n,\,t \ge 2}
\Big[
\tilde e_{n,t}\tilde e_{n,t}^\mathsf{T}
+ K_{q,n,t} P_{n,t} K_{q,n,t}^\mathsf{T}
+ (Q - K_{q,n,t} Q)
\Big].
$$

#### Mathematical properties

1. **Exact equivalence to the per-step KL gradient.** Using
   $K_{q,t}\bar P_t K_{q,t}^\mathsf{T} = Q\bar P_t^{-1} Q = K_{q,t} Q$, each
   summand rewrites identically as

   $$
   \tilde e_t \tilde e_t^\mathsf{T} + K_{q,t} P_t K_{q,t}^\mathsf{T} + (Q - K_{q,t} Q)
   = Q + K_{q,t}\big(r_t r_t^\mathsf{T} + P_t - \bar P_t\big)K_{q,t}^\mathsf{T}.
   $$

   Since
   $\mathrm{KL}_t(Q) := \mathrm{KL}(q(z_t)\,\|\,\bar p_Q(z_t)) = \frac{1}{2}[\log|\bar P_t| - \log|P_t| - D + \operatorname{tr}(\bar P_t^{-1}(r_t r_t^\mathsf{T} + P_t))]$
   has matrix derivative
   $\frac{\partial \mathrm{KL}_t}{\partial Q} = -\frac{1}{2}\bar P_t^{-1}(r_t r_t^\mathsf{T} + P_t - \bar P_t)\bar P_t^{-1}$,
   the update satisfies

   $$
   \widehat Q = Q - 2\,Q\left(\frac{\partial}{\partial Q}\,\operatorname{mean}_{n,\,t \ge 2}\mathrm{KL}_t(Q)\right)Q.
   $$

   Hence $\widehat Q = Q$ if and only if $Q$ is a stationary point of the exact
   ELBO KL term ($\partial\,\operatorname{mean}\mathrm{KL}_t/\partial Q = 0$).

2. **Monotonic KL decrease (EM/MM proof).** Writing
   $\bar p_Q(z_t) = \int p_Q(u_t, z_t)\,du_t$ with
   $p_Q(u_t, z_t) = \mathcal{N}(u_t; m_{f,t}, P_{f,t})\,\mathcal{N}(z_t; u_t, Q)$,
   Jensen's inequality yields, for any auxiliary conditional $r(u_t \mid z_t)$,

   $$
   \mathbb{E}_{q(z_t)}[\log \bar p_Q(z_t)]
   \ge \mathbb{E}_{q(z_t)\,r(u_t \mid z_t)}\!\left[\log\frac{p_Q(u_t, z_t)}{r(u_t \mid z_t)}\right],
   $$

   with equality at $r(u_t \mid z_t) = p_{Q_{\mathrm{old}}}(u_t \mid z_t)$.
   Maximizing the lower bound over $Q \succ 0$ with $r$ fixed gives the unique
   global maximizer $\widehat Q$, guaranteeing

   $$
   \operatorname{mean}_{n,\,t \ge 2}\mathrm{KL}\big(q(z_{n,t}) \,\|\, \bar p_{\widehat Q}(z_{n,t})\big)
   \le
   \operatorname{mean}_{n,\,t \ge 2}\mathrm{KL}\big(q(z_{n,t}) \,\|\, \bar p_{Q_{\mathrm{old}}}(z_{n,t})\big).
   $$

3. **Guaranteed positive semidefiniteness and diagonal form.** Each term is
   manifestly PSD: $\tilde e_t\tilde e_t^\mathsf{T} \succeq 0$,
   $K_{q,t} P_t K_{q,t}^\mathsf{T} \succeq 0$, and
   $Q - K_{q,t} Q = (Q^{-1} + P_{f,t}^{-1})^{-1} \succeq 0$ (the parallel sum
   of $Q$ and $P_{f,t}$). When `approx.is_diagonal`, the update reduces to
   $O(D)$ elementwise operations:
   $k_{q,t,i} = q_i / \bar P_{t,ii}$ and
   $\widehat Q_i = \operatorname{mean}_{n,t\ge 2}[\tilde e_{n,t,i}^2 + k_{q,n,t,i}^2 P_{n,t,ii} + q_i(1 - k_{q,n,t,i})]$.

When $\alpha = \texttt{q\_prior\_fraction} > 0$, `MVNNoiseMstep` optionally
shrinks $\widehat Q$ toward $Q_{\mathrm{prior}} = q_{\mathrm{scale}} I$:

$$
Q_{\mathrm{new}}
= \frac{\widehat Q + \alpha Q_{\mathrm{prior}}}{1 + \alpha},
\qquad
\alpha = \texttt{q\_prior\_fraction}.
$$

The default config sets `q_scale: 0.01` and `q_prior_fraction: 0.0` (unbiased
exact EM without a hardcoded prior floor). It replaces `noise` and declares
`noise` frozen from optimizer updates. The built-in transform requires the
concrete MVN approximation; unsupported representations fail explicitly.
When a minibatch has fewer than two time steps (`T < 2`), `MVNNoiseMstep`
returns the model unchanged and preserves `model.noise` (avoiding empty-slice
NaN updates). Omitting the `mvn_noise` entry leaves Q optimizer-managed.

**Caveats.**
- *Filtering vs. smoothing fixed points:* in causal filtering (`mode="filter"`),
  the Kalman innovation identity $\mathbb{E}[r_t r_t^\mathsf{T}] = \bar P_t - P_t$
  holds at the true linear-Gaussian model for every SNR, so $Q_{\text{true}}$ is
  an exact unbiased fixed point. In `mode="smooth"`, the propagated posterior
  $q(z_{t-1} \mid y_{1:T})$ already incorporates future observations via
  $\beta_{t-1}$, tightening $r_t$ relative to a causal innovation; $\widehat Q$
  remains exact for `vi.elbo`'s surrogate KL (and naturally resists low-SNR $Q$
  inflation on nonlinear flows), while exhibiting a downward bias on genuinely
  stochastic systems at low SNR.
- *Step size under $Q \ll P_{f,t}$:* because the correction scales with
  $K_{q,t} = Q(P_{f,t} + Q)^{-1}$, updates move conservatively when
  $Q \ll P_{f,t}$ (standard EM contraction under high missing information).

### Ordering and lagged statistics

All selected transforms consume the same immutable three-value forward output,
then transform the post-optimizer model in explicit order. Statistics come
from the pre-optimizer forward output but are applied to the post-optimizer
model. In particular, the Gaussian transform reconstructs readout quantities
from posterior moments and the current post-optimizer readout state. This
accepted one-step-lagged approximation avoids a second inference pass and keeps
the forward-output contract minimal.

### Exponential averaging of stochastic transform estimates

A minibatch closed-form estimate is a stochastic estimate of its population
update. Built-in transforms may therefore stabilize their target with an
`update_rate`:

```yaml
model_transformations:
  - name: gaussian_observation
    update_rate: 0.2
  - name: mvn_noise
    q_scale: 0.01
    q_prior_fraction: 0.0
    update_rate: 0.2
```

For a target $\widehat\theta$ and current constrained parameter $\theta$,
the transform applies:

$$
\theta_{\mathrm{new}}
= (1-\rho)\theta_{\mathrm{current}}
+ \rho\widehat\theta,
\qquad 0 < \rho \leq 1.
$$

`update_rate=1.0` is direct replacement and preserves the current behavior.
Smaller rates provide exponential averaging across minibatches. The rate is validated as finite and in `(0, 1]`, and is part of the
serializable transform configuration.

A Gaussian observation transform averages diagonal variances in observation
space. An MVN process-noise transform first computes its residual covariance
estimate and applies the configured Q prior:

$$
Q_{\mathrm{target}}
= \frac{\widehat Q + \alpha Q_{\mathrm{prior}}}{1+\alpha},
\qquad
\alpha=\texttt{q\_prior\_fraction},
$$

then averages $Q_{\mathrm{target}}$ with the current covariance in covariance
space before encoding it into the model's free representation. Interpolating
raw free parameters is not the specified behavior because their map to
covariance is nonlinear.

EMA uses the existing single forward output and current model leaves. It must
not invoke a second model inference pass. Transform-owned freeze paths remain
unchanged: the optimizer does not update the R/Q leaves that the transforms
replace. Basic exponential averaging requires no additional transform state;
the current model parameter is the running average. More elaborate stateful
stabilizers may add serializable transform state in a future extension.

## Multi-Device Training

When multiple devices are available, training data is automatically sharded
across them using `jax.sharding.NamedSharding`. The batch size must be a
multiple of the device count.

## Epoch Callbacks and the EpochHandler

The training loop is validation agnostic: it runs the full `max_epoch`,
computes the per-epoch training loss, and calls `on_epoch_end(model, info)`
once per finished epoch. Returning a truthy value stops training. `info` is
train-only with plain Python values:

```python
def on_epoch_end(model, info):
    # info: {"epoch", "step", "train_loss", "train_losses"}
    return info["train_loss"] != info["train_loss"]  # stop on NaN


trained = train(model, train_data, conf=trainer_conf, on_epoch_end=on_epoch_end)
```

The callback contract is just a callable. `train` always returns the
final-epoch model and has no notion of "best".

### EpochHandler

`jaxfads.training.EpochHandler` is a self-contained handler that bundles the common
policy. You construct it with the validation set and read `best_model`
afterwards:

```python
from jaxfads.training import EpochHandler, train, train_test_split
import numpy as np

train_data, valid_data = train_test_split(
    data, rng=np.random.default_rng(0), test_size=64
)

handler = EpochHandler(
    valid_data=valid_data,  # enables validation + best tracking
    checkpoint_path="runs/exp1",  # enables checkpoint/metrics/config writing
    checkpoint_every=10,  # save current model every 10 epochs
    patience=20,  # early stopping; None disables
    config=trainer_conf,  # dumped to config.yaml
)

train(model, train_data, conf=trainer_conf, on_epoch_end=handler)
best_model = handler.best_model
```

EpochHandler is fully opt-in:

- validation/best tracking require `valid_data`; it builds its own jitted
  evaluation internally, so JAX concerns stay out of user code
- with `checkpoint_path` it writes `checkpoint_epoch{NNNN}.zip`, `best.zip`,
  `metrics.json`, and (if `config` is given) `config.yaml`
- with `patience` it stops when the validation loss fails to improve for that
  many epochs; `patience=None` never stops early

## Train/Validation Split

The trainer does not split data. Split it yourself (the helper
`jaxfads.training.train_test_split` is provided) and pass the validation set to
an `EpochHandler`:

```python
from jaxfads.training import train_test_split
import numpy as np

train_data, valid_data = train_test_split(
    data, rng=np.random.default_rng(0), test_size=64
)
```

## Loss Function

The per-batch loss is:

```
loss = mean(-ELBO) + regularizer(model)
```

where:
- **ELBO** = E_q[log p(y|z)] − KL(q(z|y) ∥ p(z))
- `regularizer(model)` is an *optional* user-provided callable passed to
  `train(model, data, conf=..., regularizer=...)`. `batch_loss` itself stays a
  pure objective; the trainer composes `loss = -ELBO + regularizer(model)`.

By default no extra regularization term is added. This keeps the core library
agnostic to the latent family (not every `Approx` has a covariance-like noise).

### Example: regularizing the process-noise covariance Q

The penalty must be written in the quantity you intend to regularize. To
regularize the process-noise covariance Q, decode `model.noise` through
`model.approx` rather than penalizing the raw free parameters (which live in a
nonlinear chart and are not a meaningful function of Q):

```python
import jax.numpy as jnp


def q_regularizer(model):
    approx = model.approx
    moment = approx.canon_to_moment(approx.free_to_canon(model.noise))
    _, Q = approx.unpack(moment)  # full (D, D) covariance
    return 1e-4 * jnp.trace(Q)  # well-defined function of Q


train(model, data, conf=trainer_conf, regularizer=q_regularizer)
```


## Logging

Training progress is logged via the `jaxfads` logger. Configure it before
calling `train`:

```python
from jaxfads import configure_logging

configure_logging("INFO")  # console output
configure_logging("DEBUG", file_path="train.log")  # + file output
```

## Checkpointing

For the normative distinction between self-contained model saves and
resumable training checkpoints, see [Reproducibility](reproducibility.md).

Save and load trained models:

```python
from jaxfads import XFADS

XFADS.save(trained_model, "model.zip")
model = XFADS.load("model.zip")
```
