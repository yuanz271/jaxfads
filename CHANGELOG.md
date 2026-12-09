# Changelog

## Unreleased

* **Bug fix (Gaussian ELBO):** Fixed `Gaussian.eloglik_moments` to compute the
  exact expected log-likelihood `E_q[log p(y | z)]` via `quadratic_diag(C, cov)`
  rather than the marginalized log-density `log E_q[p(y | z)]`, restoring a
  valid ELBO and matching `GaussianObservationMstep`.
* **Bug fix (missing observations):** Masked non-finite entries in `y` inside
  `Poisson.eloglik_moments` and `Gaussian.eloglik_moments` so missing
  observations no longer produce `NaN` ELBO or gradients.
* Fixed `MVN.natural_to_moment` to use the same damped precision `J + _EPS * I`
  for both `mean` and `cov`, updated `MVN.free_from_kw` to respect the active
  default float dtype (`jnp.result_type(1.0)`), and fixed `core._bismooth`'s
  initial `moment_p[0]` to use `nature_prior`.
* Extracted `EpochHandler` into `jaxfads.training.handlers`, unified config
  registration with `register_model_transformation` and `register_likelihood`,
  and marked `jaxfads.ilqr` as an internal utility.
* Added value `__eq__`/`__hash__` to `MVN` and `Integrator` subclasses (so
  `eqx.tree_equal` works on saved/loaded `XFADS` models), added
  `MVN.cov_to_free(cov)`, removed redundant intermediate `_EPS` damping in
  `MVN.moment_to_natural` and `MVN.moment_to_canon`, added
  `base.MomentUnpackable`, and replaced private `obs_conf._approx_name`
  injection with `Observation.validate_approx(approx)`.
* Fixed `core._site_filter` (used by `filter`, `smooth`, and `causal`) and
  `core.nofilt` so `moment_p[0]` is the initial-state prior `p(z_1)` rather
  than the `t=1` posterior, restoring the `KL(q(z_1) || p(z_1))` term in the
  ELBO.
* Added `Observation.eloglik_moments(t, mean, cov, y)` and the derived
  read-only `Observation.supports_moment_likelihood` property to replace
  `hasattr`-based dispatch in `XFADS`, and updated `XFADS.latent_moments` /
  `XFADS.eloglik` to honor the passed `approx` consistently.
* Added public read-only `MVN.rank`, `MVN.is_full`, and `MVN.is_diagonal`
  properties and migrated cross-module callers (`HidaMatern`, `MVNNoiseMstep`)
  off private `MVN._layout` / `MVN._rank` attributes.
* Simplified `HidaMatern` kernel specification (`_KernelSpec`) and system
  assembly, and locked `prior_and_noise_cov()` output dtype to `Af.dtype`.

## 0.12.0

* **Breaking (direct component callers):** `GLM`, `make_readout`, and
  `_fa_init` now read `conf.latent_dim` (injected by `XFADS.__init__`), and
  `gaussian_observation_stat` takes `(t, y, mean, cov, readout)`. (#21)
* Added `HidaMatern` (`jaxfads.dynamics.HidaMatern`), a fixed discrete-time
  Hida–Matérn GP-LDS prior (`order in {0, 1, 2}`, compact `order + 1` real
  blocks when `omega == 0`, `2 * (order + 1)` real-embedded blocks when
  `omega != 0`) with coupled correlation-scaled `(Q0, Qf)` initialization and
  automatic model-owned freezing (`dynamics.Af`, `noise`,
  `unconstrained_prior_natural`). (#21)
* Separated **state space** (`state_dim`), **latent space** (`latent_dim`),
  and **observation space** (`observation_dim`): `Dynamics` exposes optional
  default hooks (`fixed_prior`, `latent_dim`, `state_to_latent`,
  `init_prior_and_noise`, `validate_integrator`, `frozen_paths`), `XFADS`
  exposes `latent_moments(moment)` / `eloglik(...)` / `frozen_paths()`, and
  `GLM` / `Gaussian` / `Poisson` expose `eloglik_moments(t, mean, cov, y)`. (#21)
* `integrators.Identity` now acts as a pure pass-through integrator (ignoring
  `dyn_conf.dt`), and `train()` fails fast when a transform's `frozen_paths`
  conflicts with `model.frozen_paths()`. (#21)
* Fixed Poisson Factor Analysis readout initialization (`Poisson.link_weight`
  in `GLM.initialize`) to convert count-space loadings into log-rate space
  (`weight / max(rate, _EPS)`) rather than keeping `C` in count units. (#21)

## 0.11.2

* Simplified `Gaussian.eloglik` using the whitened Woodbury form
  (`I + L_z^T K L_z`) and unified `quadratic_diag` (shared between
  `Poisson.eloglik` and `GaussianObservationMstep`) under
  `jax.default_matmul_precision("highest")` to avoid TF32 precision loss on
  CUDA GPUs.
* Restored unchunked `jax.vmap` in `batch_elbo` (eliminating `lax.map`
  compilation and sharding overhead) while broadcasting 1D `(T,)` `times`
  inputs across the batch dimension, and removed the unused
  `if model_transformations:` branch in `train_step`.

## 0.11.1

* Reduced GPU/XLA memory usage during training by contracting
  `diag(C Cov(z) C^T)` via `(D_obs, D^2)` in `Poisson.eloglik` and
  `GaussianObservationMstep`, checkpointing `batch_elbo` in flattened chunks
  via `jax.lax.map`, reusing one Cholesky factorization in `Gaussian.eloglik`,
  removing an unused scan output in `_site_filter`, and avoiding unusable
  `batch` buffer donation in `train_step`.

## 0.11.0

* **Default behavior change:** `MVN` now defaults to
  `use_sigma_points=True` -- propagating `q(z_{t-1})` through the
  transition uses deterministic unscented-transform (UT) sigma points
  instead of Monte Carlo sampling by default. `Approx.transition_points`
  is a new, overridable hook (returns `(points, weights)` for this
  propagation step); `MVN(use_sigma_points=False)` restores the previous
  Monte Carlo behavior exactly, bit-for-bit. Real-data validation across
  `state_dim` 8/16/32 showed UT is never worse, and often better/cheaper,
  than Monte Carlo on posterior-RMSE. See the prediction-step propagation
  section in `docs/algorithm.md`.
* **Breaking:** M-step updates are now trainer-owned post-optimizer
  transformations. Gaussian R updates are selected with
  `model_transformations=(GaussianObservationMstep(),)`. The built-in MVN Q
  policy is configured through ordered serializable trainer transform entries;
  the default entries enable `gaussian_observation` and `mvn_noise`, and the
  trainer constructs and initializes `MVNNoiseMstep` before optimizer state
  creation. Model/component
  M-step APIs and epoch-local M-step accumulation have been removed. See
  `docs/training.md`.
* Added `cuda12`/`cuda13` optional-dependency extras
  (`pip install jaxfads[cuda12]` or `jaxfads[cuda13]`) for one-step GPU
  installs; the base `jax` dependency stays CPU-only. The two extras are
  mutually exclusive (each pulls in a distinct jaxlib/CUDA build);
  `cuda13` also drops some older GPU architectures (Maxwell/Volta/Pascal)
  that `cuda12` still supports.
* Removed the superseded direct-replacement `mstep_mode` trainer cadence
  and its redundant full-dataset recomputation path.

## 0.10.0

* `Gaussian.eloglik` now computes the analytic expected log-likelihood via a
  Woodbury/matrix-determinant-lemma form for the diagonal-plus-low-rank
  observation covariance, instead of building a dense
  `(observation_dim x observation_dim)` matrix. This cuts the dominant cost
  from `O(observation_dim^2)` memory / `O(observation_dim^3)` time to
  `O(observation_dim * state_dim^2 + state_dim^3)`, fixing an out-of-memory
  failure with high-dimensional observations and a linear readout (e.g.
  `observation_dim=497`, `state_dim=21`, `batch_size=16`). Verified to match
  the previous dense implementation to ~1e-7 in log-density and ~1e-5 in
  gradients.
* Upgraded the supported `jax` range: the transitive `jax<0.7.0` cap
  (inherited from `gearax`) is gone, `jax` now resolves to the latest
  release (0.11.0) with no `[tool.uv] override-dependencies` needed, and
  `requires-python` is bumped to `>=3.12` (jax 0.11.0 dropped Python 3.11
  support). This required switching to `tfp-nightly[jax]` (stable
  `tensorflow-probability` still depends on a jax internal removed in
  0.7.0) and requesting explicit `Auto` mesh axes in `trainer.py`'s device
  mesh to keep `eqx.filter_shard` working under jax's newer
  "sharding-in-types" default (jax >=0.9.0).
* Documented that custom `param_schedule` functions should anneal
  constrained (e.g. variance) values and convert to free-form parameters
  only as the final step, since interpolating in free-form space directly
  would distort the intended path. The dedicated `noise_schedule` helper
  was removed.

## 0.9.0

* **Breaking:** the default optimizer is now **vanilla Adam**
  (`optax.adam(conf.learning_rate)`) with no gradient clipping, no gradient
  noise, and no weight decay. `clip_norm`, `noise_eta`, `noise_gamma`, and
  `weight_decay` were all removed from the trainer config. Rationale: in a
  plugin framework the trainer cannot know which leaves are weights vs
  variances/biases (so no weight decay), and gradient noise/clipping can
  destabilize sensitive objectives -- e.g. chaotic dynamical-systems
  reconstruction, where `optax.add_noise`'s large early-training stochasticity
  prevented the model from settling onto the true attractor. Clipping, weight
  decay, gradient noise, and custom schedules are now all opt-in via a
  user-supplied `optimizer=`; `freeze_paths` is still applied on top. Removing
  `add_noise` also avoids an `add_noise` + `donate="all"` buffer-aliasing
  crash in the jitted loop.
* `train` now accepts `param_schedule=` (a `Callable[[model, step], model]`)
  applied at the start of every training step, for driving an arbitrary model
  attribute through a step-indexed `optax` schedule. `freeze_paths` should
  list the scheduled attribute so the optimizer's own gradient-based update
  does not fight the schedule.
* KL warm-up is now driven by an `optax` schedule built from
  `conf.kl_warmup_steps`, evaluated on the training step and passed as the
  `beta` KL weight. `beta` stays an objective coefficient (never routed through
  the optimizer).
* **Breaking:** `batch_loss` is now a pure objective evaluator
  `batch_loss(model, batch, key, *, beta=1.0)`; the `step`, `kl_warmup_steps`,
  and `noise_regularizer` arguments were removed. Callers compute the KL weight
  and pass `beta` directly.
* **Breaking:** the model regularizer is no longer a config field
  (`conf.noise_regularizer` removed). Pass it directly as
  `train(model, data, conf=..., regularizer=...)`; the trainer composes
  `loss = -ELBO + regularizer(model)`. The config stays serializable.
* The training loop now supports **params-aware** optimizers (those that read
  the current parameters at update time): decoupled weight decay (`adamw`,
  `add_decayed_weights`), trust-ratio methods (`lamb`, `lars`), and
  learning-rate-free methods (`optax.contrib.prodigy`, `dadapt_adamw`). The loop
  carries the trainable-array partition as optimizer state (rebuilding the model
  only inside the loss) and initializes the optimizer on a copy of the params,
  so any `optax.GradientTransformation` passed via `optimizer=` works.
* **Breaking:** the default optimizer no longer applies weight decay, and
  `weight_decay` was removed from the trainer config. In a plugin framework the
  trainer cannot know which leaves are weight matrices vs variances/biases, so
  it makes no decay assumption. `train` now accepts
  `optimizer=` (an `optax.GradientTransformation`); pass your own optimizer for
  (masked) weight decay or custom schedules. `freeze_paths` is still applied on
  top of either the default or a supplied optimizer.

## 0.8.0

* **Breaking:** `train` no longer splits data or handles validation. Its
  signature is now `train(model, train_data, *, conf, on_epoch_end=None)` and it
  returns the final-epoch model. Removed `valid_ratio`, `validation_size`,
  `min_epoch`, `min_iter`, `max_iter`, and `beta` from the trainer config.
* Added `EpochHandler`, a self-contained epoch-level handler owning validation,
  best-model tracking, periodic checkpointing, metrics, and optional early
  stopping. Construct it with `valid_data` and pass it as `on_epoch_end`; read
  `EpochHandler.best_model` afterwards.
* Exposed `train_test_split` for callers to build their own train/validation
  split.
* Vendored the training loop locally (previously from `gearax.trainer`).

## 0.7.0

* Renamed the public dynamics/integrator terminology to `Dynamics` / `Integrator` with short concrete classes (`Identity`, `OU`, `Functional`, `Euler`, `RK4`).
* Removed legacy compatibility aliases and import shims for `state_maps` / `steppers`.
* Removed `dyn_conf.system_type`; users now choose the appropriate dynamics and integrator directly.
* Updated the docs, examples, benchmarks, and tests to the new canonical names.

## 0.6.0

* Added `NOFILT` mode for encoder-defined latent states.
* Added PCA dynamics tooling and the ELBO-vs-MSE equivalence notes.
* Added benchmark and example support for the PCA / dynamics workflow.

## 0.5.0

* Unified the Gaussian approximation API around `MVN(dim, rank)`.
* Simplified low-rank / full-rank encoder sizing and related configuration.
* Updated docs, tests, and benchmarks to the rank-based MVN layout.

## 0.4.0

* Split latent dynamics into separate dynamics and integrator abstractions.
* Added declarative function-backed dynamics.
* Updated the examples and tests to use the new dynamics pipeline.

## 0.3.0

* Added `filter`, `smooth`, and `causal` inference modes.
* Added declarative parameter freezing via `freeze_paths`.
* Stabilized the low-rank MVN / LoRa path with additional smoke coverage.

## 0.2.0

* Added KL warmup annealing via `kl_warmup_steps`.
* Refactored the dynamics / noise layout and moved dynamics into a dedicated subpackage.
* Overhauled the Van der Pol example and added flow-field evaluation tooling.

## 0.1.0

* Initial public release.
