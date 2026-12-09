# Distribution Design

For the configuration and artifact reproducibility contract, see
[Reproducibility](reproducibility.md).

## Overview

The distribution system follows a two-layer design:

1. **`Approx` ABC** — defines the exponential-family interface.  Natural
   and moment parameters are **flat arrays** (required for array arithmetic).
   Canon and free-form parameters are **pytrees** (distribution-specific
   layout handled natively by JAX/Equinox/optax).
2. **Subclasses** (e.g. `MVN`) — define the concrete pytree structure and
   implement conversions between all four forms.

The core algorithm (`core.py`, `vi.py`) interacts only with the `Approx`
interface.  Distribution-specific callers (e.g. `observations.py`) access
subclass methods directly through the concrete instance.

**Observation-model note (GLM):** the built-in `GLM` observation model uses an
analytic expected log-likelihood that currently relies on MVN-specific helpers
(`approx.unpack(moment)`). As a result, it supports only the `MVN` latent
approximation.

For constructor-time fail-fast errors, `XFADS` calls
`observation.validate_approx(self.approx)` (default no-op on `Observation`;
`GLM` requires `MVN`). Direct callers constructing `GLM` outside `XFADS` do not
need any private config keys.

### Subclass Registration

Subclasses are discovered via `Approx.get_subclass("MVN")` using
`SubclassRegistryMixin.__init_subclass__`.  Registration happens when
the subclass module is imported.  Built-in distributions are registered
by a side-effect import in `smoother.py`:

```python
from . import distributions  # registers Approx subclasses
```

Plugin distributions in external packages register on user import.

## Parameter Forms

Terminology note:
- **Moment parameters** (`μ`) mean the expected sufficient statistics
  `E[T(z)]` of the exponential family.
- `predictive_moment(z, noise)` returns conditional moments
  `E[T(z_t) | z_{t-1}]`.
- For the transition model:
  - **predictive moments** (Eq 4): `μ_θ(z_{t-1}) = E_{p(z_t|z_{t-1})}[T(z_t)]`
  - **expected predictive moments** (Eq 12): `E_{π(z_{t-1})}[μ_θ(z_{t-1})]`.

See `docs/notation.md` for mathematical naming/notation.

Every exponential-family distribution has four representations:

| Form | Type | Reason | Example (MVN) |
|------|------|--------|---------------|
| **Free-form** | flat array | Optimized by optax; encoder outputs live in this space | MVN: flat `Array` |
| **Canon** | pytree | Human-readable, constraints satisfied | `MVNParam(loc, chol)` with `diag(chol) > 0` |
| **Natural** (η) | flat array | Additive updates in filtering: `η_f = η_p + α` | `[h, J_flat]` (precision-like block) |
| **Moment** (μ) | flat array | Natural↔moment conversions, sampling, KL | `[E[z], E[-½ zzᵀ]_flat]` |

**Why natural and moment must be flat:**
- Natural: additive updates `η_p + α_t` require element-wise addition
- Moment: averaging (Eq 12) and passing flat vectors to sampling/KL backends

**Why canon is a pytree:**
- Each subclass defines its own constrained parameter structure (e.g. `MVNParam`)
- Constraints (e.g. softplus) apply to individual leaves
- Equinox stores pytree fields on modules directly

**Why free-form is flat:**
- Encoders output flat unconstrained vectors for additive filtering updates.
- Flat free-form makes it easy to store and optimize parameters (including
  encoder outputs) without manual flatten/unflatten.

## Conversion Flow

```
free_from_kw(**kwargs)
        │
        ▼
    free-form (flat)   ◄──── stored on XFADS, optimized by optax
        │
   free_to_canon
        │
        ▼
  canon (pytree)  ◄── valid, human-readable parameters
        │
        ├── moment_to_natural ∘ canon_to_moment
        │           │
        │           ▼
        │       natural (flat)  ◄── additive updates in filtering
        │           │
        │      natural_to_moment
        │           │
        └── canon_to_moment (direct, numerically stable)
                    │
                    ▼
            moment (flat)  ◄── sampling, KL
                    │
              moment_to_canon
                    │
                    ▼
              canon (pytree)
```

Each arrow is an `Approx` method.  The reverse direction is available
where needed (`canon_to_free`, `moment_to_natural`, `moment_to_canon`).

## `Approx` ABC Interface

Quick reference (public API):

| Method | Input → Output | Notes |
|--------|----------------|------|
| `free_from_kw(**kw)` | `kw → free` | Create free-form parameters from a serializable spec. |
| `free_to_canon(free)` | `free → canon` | Apply constraints (e.g. softplus). |
| `canon_to_free(canon)` | `canon → free` | Inverse constraints. |
| `canon_to_moment(canon)` | `canon → moment` | Canon → moment conversion. |
| `moment_to_canon(moment)` | `moment → canon` | Moment → canon conversion. |
| `natural_to_moment(natural)` | `natural → moment` | Natural → moment conversion. |
| `moment_to_natural(moment)` | `moment → natural` | Moment → natural conversion. |
| `free_size()` | `() → int` | Size of encoder free-form output vector (defaults to `param_size()`). |
| `free_to_natural(free)` | `free → natural` | Convert free-form output into an additive natural update. |
| `sample_by_moment(key, moment, n)` | `moment → samples` | Sampling from the distribution parameterized by `moment`. |
| `transition_points(key, moment, mc_size)` | `moment → (points, weights)` | Representative points/weights for prediction-step propagation; see [Algorithm](algorithm.md#transition-point-propagation). |
| `predictive_moment(z, noise)` | `(z, noise) → moment` | Computes a noise-included conditional moment. |
| `kl(moment1, moment2)` | `moment × moment → scalar` | KL between two distributions. |

### Initialization

| Method | Signature | Role |
|--------|-----------|------|
| `free_from_kw` | `(**kwargs) → Array` | Create free-form flat params from serializable spec |
| `param_size` | `() → int` | Natural/moment parameter vector size |
| `free_size` | `() → int` | Encoder free-form output size (defaults to `param_size`) |

### Canon ↔ free-form (flat ↔ pytree)

| Method | Signature | Role |
|--------|-----------|------|
| `free_to_canon` | `(free_flat) → canon_pytree` | Apply constraints (e.g. softplus) |
| `canon_to_free` | `(canon_pytree) → free_flat` | Inverse constraints |

### Canon ↔ moment (pytree ↔ flat)

| Method | Signature | Role |
|--------|-----------|------|
| `canon_to_moment` | `(canon_pytree) → μ_flat` | Pack pytree into flat moment array |
| `moment_to_canon` | `(μ_flat) → canon_pytree` | Unpack flat moment array into pytree |

### Natural ↔ moment (flat ↔ flat)

| Method | Signature | Role |
|--------|-----------|------|
| `natural_to_moment` | `(η_flat) → μ_flat` | Natural to moment conversion |
| `moment_to_natural` | `(μ_flat) → η_flat` | Moment to natural conversion |

### Inference (flat arrays)

| Method | Signature | Role |
|--------|-----------|------|
| `sample_by_moment` | `(key, μ, n) → z` | Draw `n` samples from the distribution |
| `transition_points` | `(key, μ, mc_size) → (points, weights)` | Prediction-step propagation policy (default: MC; `MVN` defaults to unscented-transform sigma points) |
| `kl` | `(μ₁, μ₂) → scalar` | KL divergence `KL(p₁ ‖ p₂)` |
| `predictive_moment` | `(z, noise) → μ_flat` | Conditional moment parameters `E[T(z_t) | z_{t-1}]` |

### Usage in XFADS

```python
# Construction — static Approx plus free-form flat arrays on the module
self.approx = approx
self.noise = approx.free_from_kw(scale=1.0)
self.unconstrained_prior_natural = self.approx.free_from_kw(scale=1.0)

# Inference — derive natural/moment on the fly
prior_natural = self.approx.moment_to_natural(
    self.approx.canon_to_moment(
        self.approx.free_to_canon(self.unconstrained_prior_natural)
    )
)
noise = self.approx.canon_to_moment(self.approx.free_to_canon(self.noise))

# Encoder outputs are flat arrays → additive natural updates
# (encoders output flat unconstrained updates for additive filtering)
def _free_to_natural(free_flat):
    return self.approx.free_to_natural(free_flat)

alpha = _free_to_natural(encoder(y))
```

### Notes

- `predictive_moment(z, noise)` is **single-state**: it takes one dynamics output
  `z` with shape `(D,)` and transition noise parameters `noise` (flat array; use
  `jnp.array([])` if unused). It returns **moment parameters** (expected
  sufficient statistics) `E[T(z_t) | z_{t-1}]` in a flat vector form.
- Point-set averaging across propagated points of `z_{t-1}` is handled outside
  the distribution (in `core.expected_predictive_moment` /
  `core._average_predictive_moment`) via weighted averaging over
  `approx.transition_points`.
- Encoder outputs remain flat arrays in the approximation's encoder free-form
  space and are converted directly via `approx.free_to_natural(free_flat)`.
  For `MVN`, `free_to_natural` maps `[h, d_free, L]` to
  `[h, diag(softplus(d_free)) + L Lᵀ]` (or `[h, softplus(d_free)]` when
  `rank=0`).
- Encoders are `Approx`-agnostic: they only need the flat parameter-vector
  lengths (`param_size` for `BetaEncoder` inputs and `free_size` for
  `AlphaEncoder` / `BetaEncoder` outputs). `XFADS` injects both `param_size`
  and `free_size` into `enc_conf` when constructing the encoders.

## MVN Subclass

`MVN(dim, rank, *, use_sigma_points=True, ut_alpha=1.0, ut_kappa=0.0)`
implements a multivariate normal exponential family where `rank` controls the
encoder precision structure and the internal EF layout:

### Canon (`MVNParam`) vs Free-Form Layout

```python
class MVNParam(NamedTuple):
    loc: Array   # (D,)
    chol: Array  # (D, D) lower-triangular covariance Cholesky factor
```

- **Canon** is an `MVNParam(loc, chol)` pytree where `chol` is the
  lower-triangular **covariance** Cholesky factor with positive diagonal entries.
- **Free-form** is a **flat `Array`** (`[loc, prec_chol_free_flat]` for
  `rank > 0` or `[loc, prec_diag_free]` for `rank == 0`) parameterizing the
  **precision** Cholesky factor with unconstrained diagonal entries;
  `free_to_canon` constrains the diagonal via softplus and inverts to recover
  covariance `chol`.

### Flat layouts

**Moment** (flat array): moment parameters `μ = E[T(z)]` with
`T(z) = [z, -½ zzᵀ]`:

- `[E[z] (D), E[-½ zzᵀ] (D×D) flattened]` → total `D + D²`.

**Natural** (flat array): natural parameters `[h, J_flat]` where `J` is the
precision matrix:

- `[h (D), J (D×D) flattened]` → total `D + D²`.

### Gaussian transition sufficient statistics

For the transition:

```
z_t | z_{t-1}=z  ~  N( f(z), Q )
```

With `T(z_t) = [z_t, -½ z_t z_tᵀ]`, the conditional moment parameters are:

- `E[T₁(z_t) | z] = μ = f(z)`
- `E[T₂(z_t) | z] = -½ (Q + μ μᵀ)`

`MVN.predictive_moment(z, noise)` returns exactly these conditional moment
parameters in the flat moment layout.

### Diagonal MVN variant

`MVN(dim, rank=0)` uses diagonal sufficient statistics:

- `T(z) = [z, -½ (z ⊙ z)]`

and therefore stores flat moment/natural parameters of size `2D`.

For caller uniformity, `MVN.unpack(moment)` still returns a *full* covariance
matrix of shape `(D, D)` (diagonal in value).

### Additional methods and properties (MVN-specific)

| Member | Role |
|--------|------|
| `rank` | Read-only `int` rank of the encoder precision factor (`0` for diagonal). |
| `is_full` | Read-only `bool`; `True` for full-covariance EF layout (`rank > 0`). |
| `is_diagonal` | Read-only `bool`; `True` for diagonal EF layout (`rank == 0`). |
| `pack(mean, cov) → moment` | Convert `(E[z], Cov(z))` into moment parameters `E[T(z)]`. |
| `unpack(moment) → (mean, cov)` | Extract `(E[z], Cov(z))` from moment parameters. |
| `cov_to_free(cov) → free` | Encode zero-mean covariance `cov` into free-form parameters. |

## Observation Likelihoods vs Latent Approximations

The codebase has two distinct distribution concerns:

| Concern | Class | Requirements | Constraint |
|---------|-------|-------------|------------|
| **Latent posterior** | `Approx` | Natural/moment parameterization, KL, sampling, predict | Must be exponential family |
| **Observation likelihood** | `Likelihood` | `eloglik`, `eloglik_moments`, `link`, `link_weight` | None — can be any distribution |

These are fundamentally different:

- **`Approx`** needs the exponential-family machinery (natural parameters
  for additive filtering updates, moment parameters for KL and sampling).
- **Observation likelihoods** (Poisson, Gaussian, Bernoulli, etc.) only
  need to evaluate `E_q[log p(y | z)]`.  They are not restricted to
  exponential families — any density or even a neural likelihood works.
  Built-in `GLM` likelihoods are registered via `register_likelihood`
  (`jaxfads.observations`).

### Why `approx` is passed to `eloglik`

The `approx` parameter enables subclasses to choose their evaluation
strategy:

- **Analytical** (both built-in `Gaussian` and `Poisson` GLM likelihoods with
  Gaussian posteriors): compute closed-form `E_q[log p(y | f)]` from latent
  moments `(mean, cov)` — exact, zero Monte Carlo variance, and `O(D_obs K^2)`
  via `quadratic_diag(C, cov)`.
- **Monte Carlo** (custom non-conjugate or neural observation models):
  use `approx.sample_by_moment` to draw samples and average
  `log p(y | z)`.

This coupling is deliberate — it lets each `Observation` subclass
pick the most efficient evaluation path for its likelihood family
and the given posterior approximation.

### State, latent, and observation spaces

XFADS distinguishes three conceptual spaces: Markov **state space**
(`state_dim = L`, where `Dynamics`, `Approx`, filtering, and ELBO KL operate),
**latent space** (`latent_dim = K`, transformed from state space via
`Dynamics.state_to_latent`, identity by default), and **observation space**
(`observation_dim = N`, read out from latent space by `Observation`).

`Dynamics` exposes optional default hooks (`fixed_prior`, `latent_dim`,
`state_to_latent`, `init_prior_and_noise`, `validate_integrator`, and
`frozen_paths`) that default to identity/no-ops. `Observation` exposes
`eloglik_moments(t, mean, cov, y)` (raising `NotImplementedError` by default)
and a derived read-only `supports_moment_likelihood` property (`True` when a
subclass overrides `eloglik_moments`, as `GLM` does). Dynamics with auxiliary
Markov states (such as `HidaMatern`) map state moments `(mean_z, cov_z)` into
latent space `(mean_f, cov_f)` via `XFADS.latent_moments(moment)` before
`Observation.eloglik_moments` and `GaussianObservationMstep`, without
introducing a second `Approx` instance.

## Adding a New Distribution

1. Subclass `Approx` in a new module under `src/jaxfads/distributions/`.
2. Define a pytree type (e.g. a `NamedTuple`) for canon/free-form params.
3. Implement all abstract methods from the ABC.
4. Define any distribution-specific methods as regular methods on the subclass.
5. Re-export from `src/jaxfads/distributions/__init__.py` (triggers registration).
6. Add tests in `tests/test_distribution.py`.
7. The subclass is automatically discoverable via
   `Approx.get_subclass("ClassName")` (from `SubclassRegistryMixin`).
