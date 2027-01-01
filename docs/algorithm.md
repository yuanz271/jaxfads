# XFADS Algorithm

Reference: Dowling, Zhao, Park (2024). *eXponential FAmily Dynamical Systems
(XFADS): Large-scale nonlinear Gaussian state-space modeling.* NeurIPS 2024.
[arXiv:2403.01371](https://arxiv.org/abs/2403.01371)

See also: [Quickstart](quickstart.md), [Dynamics](dynamics.md),
[Training](training.md), and [Reproducibility](reproducibility.md).

## Problem Setting

State-space model with latent states `z_t ∈ ℝ^L` and observations `y_t`:

```
p(y_{1:T}, z_{1:T}) = p(z_1) ∏_t p(y_t | z_t) p(z_t | z_{t-1})
```

The dynamics are **nonlinear Gaussian** (Eq 1 of paper):

```
p(z_t | z_{t-1}) = N(z_t | m_θ(z_{t-1}), Q_θ)
```

where `m_θ` is a neural network and `Q_θ` is learnable state noise.

## Exponential Family Formulation

The dynamics are written in exponential family form with sufficient
statistics $T(z) = [z,\, -\tfrac{1}{2} z z^\top]$:

- **Natural parameters** (Eq. 3): $\lambda_\theta(z_{t-1}) = [Q^{-1} m_\theta(z_{t-1}),\, Q^{-1}]$, so that $\lambda_\theta^\top T(z) = m_\theta^\top Q^{-1} z - \tfrac{1}{2} z^\top Q^{-1} z$.
- **Moment parameters** (Eq. 4): $\mu_\theta(z_{t-1}) = [m_\theta(z_{t-1}),\, -\tfrac{1}{2}(m_\theta m_\theta^\top + Q)]$.

## Variational Approximation

Instead of parameterizing `q(z_t | z_{t-1})` directly (as in DKF/DVBF),
XFADS uses **pseudo-observations** — Gaussian potentials that encode data
(Eq 9):

```
p(ỹ_t | z_t) ∝ exp(λ̃_t^T T(z_t)) = exp(k_t^T z_t - ½ ||K_t z_t||²)
```

These are combined with the prior via Bayes' rule (Eq 10):

```
q(z_{1:T}) = ∏ p(ỹ_t | z_t) · p_θ(z_{1:T}) / p(ỹ_{1:T})
```

This imposes the latent dependency structure of the generative model onto
the posterior, unlike black-box approaches.

## Variational Filtering (Core Algorithm)

Two-step recursion (Eqs 12-13):

### Step 1 — Variational Predict (Eq 12)

Moment-matching (forward KL minimization):

```
μ̄_t = E_{π(z_{t-1})}[μ_θ(z_{t-1})]

where the *predictive moment function* (Eq. 4) is

μ_θ(z_{t-1}) = E_{p(z_t|z_{t-1})}[T(z_t)]
```

Approximated via reparameterization trick with `S` samples (Eq 22):

```
μ̄_t ≈ (1/S) Σ_s μ_θ(z^s_{t-1})     where z^s_{t-1} ~ π(z_{t-1})

In code this is implemented by `core.expected_predictive_moment`:
- sample `z_{t-1}^s ~ π(z_{t-1})`
- compute dynamics mean `f(z_{t-1}^s)`
- compute conditional moments via `approx.predictive_moment(f(z_{t-1}^s), noise)`
- average across samples
```

This gives predictive mean `m̄_t = (1/S) Σ m_θ(z^s)` and covariance
`P̄_t = M̄_c M̄_cᵀ + Q` (Eq 23), where `M̄_c` is the centered sample
matrix — a natural low-rank structure.

### Transition-point propagation

The prediction expectation is delegated to the approximation family through:

```python
points, weights = approx.transition_points(key, moment, mc_size)
```

`points` has shape `(n_points, state_dim)` and `weights` has shape
`(n_points,)`. Core inference propagates the points through the latent
transition, evaluates the predictive moment at each point, and computes the
weighted average. The process-noise moment is part of the predictive-moment
operation, not the point-selection policy.

#### Monte Carlo policy (base `Approx` default; opt-in for `MVN`)

The base `Approx.transition_points` policy—and `MVN(use_sigma_points=False)`—draws
independent samples from the distribution represented by `moment` and assigns
uniform weights:

$$
z_i \sim q(z),
\qquad
w_i = \frac{1}{S},
\qquad
S=\texttt{mc\_size}.
$$

When `mc_size <= state_dim`, the between-point covariance has rank at most
`mc_size - 1`; the resulting approximation can be poorly conditioned for a
full-dimensional predictive spread.

#### MVN symmetric Hadamard sigma points

`MVN` uses deterministic symmetric Hadamard sigma points by default
(`use_sigma_points=True`; set `use_sigma_points=False` to use Monte Carlo).

**Issue and motivation (high-$D$ UT straddling vs. negative weights).**
Consider any symmetric axis-aligned $2D+1$ unscented-transform (UT) rule
$X_0 = m$, $X_{\pm i} = m \pm r L_{:,i}$ ($L L^\mathsf{T} = P$) with a single
weight set $(w_0, w_i)$ used for moment-space averaging. Matching the
covariance $P$ and normalization $\sum_j w_j = 1$ forces:

$$
2 w_i r^2 = 1 \implies w_i = \frac{1}{2 r^2},
\qquad
w_0 = 1 - 2 D w_i = 1 - \frac{D}{r^2}.
$$

This imposes a strict dilemma in high dimension $D$:

- *Non-negative weights ($w_0 \ge 0$)* hold if and only if $r \ge \sqrt{D}$
  (attained at $r = \sqrt{D}$, $w_0 = 0$, $w_i = \frac{1}{2D}$, the cubature
  rule). Then every coordinate's 4th central moment is
  $\sum_j w_j (u_{j,k})^4 = r^2 \ge D$ instead of the Gaussian value $3$,
  causing $O(D)$ straddling error on nonlinear flows even when the extra
  dimensions are completely decoupled.
- *Smaller spread ($r < \sqrt{D}$, e.g. scaled UT $\alpha < 1$)* forces
  $w_0 < 0$. Moment-space averaging $\bar\mu = \sum_j w_j \mu(X_j)$ is then no
  longer a convex combination and can yield indefinite predictive covariances;
  for example, on $f(z) = \sum_{i=1}^D z_i^2$ at $z \sim \mathcal{N}(0, I_D)$,
  $\bar m = D$ and $\sum_j w_j f(X_j)^2 = D r^2$, giving predictive variance
  $P_f = D(r^2 - D) < 0$ whenever $r < \sqrt{D}$.

**Construction.** Let $M = 2^{\lceil \log_2 D \rceil}$ and let
$H_M \in \{-1, +1\}^{M \times M}$ be the Sylvester Hadamard matrix
($H_M^\mathsf{T} H_M = M I_M$). Taking the first $D$ columns $H = H_M[:, :D]$
and forming the symmetric offset matrix
$U = \begin{bmatrix} H \\ -H \end{bmatrix} \in \{-1, +1\}^{2M \times D}$
gives $2M \in [2D,\, \max(2, 4D - 4)]$ points ($2D$ whenever $D$ is a power of 2):

$$
X_j = m + L U_{j,:}^\mathsf{T},
\qquad
w_j = \frac{1}{2M}
\quad (j = 1, \ldots, 2M),
$$

where $L L^\mathsf{T} = \tilde P$, with $\tilde P$ the effective covariance used
for propagation. Reconstructing covariance from packed second moments loses
low-order float32 bits when $\|m\|^2 \gg P$, and a near-singular covariance can
acquire small negative round-off eigenvalues. Let $\hat P$ be the unpacked
covariance, which already includes the diagonal floor $\epsilon_0 I$
($\epsilon_0 = \texttt{\_EPS}$): for diagonal MVN $\tilde P = \hat P$ is the
recovered diagonal covariance (elementwise variances clamped below by
$\epsilon_0$), so it is not necessarily the original $P$ under cancellation and
needs no Cholesky jitter. For full MVN, Cholesky factorization of unpacked
moment covariances (for sigma points, `moment_to_canon`, KL, and Monte Carlo
sampling) adds a second fixed diagonal jitter $\epsilon_0 I$:

$$
\tilde P = \hat P + \epsilon_0 I.
$$

This jitter is cheap and scale-independent (no eigendecomposition is used). In
exact arithmetic $\tilde P = P + 2\epsilon_0 I$, and in float32 when $\|m\|^2 \gg
P$ the reconstructed $\hat P$ can already differ from $P$ non-isotropically due
to round-off. Thus, for full MVN the sigma-point second moment is the effective
*recovered* covariance $\tilde P$, not the raw underlying $P$. The fixed jitter
can improve conditioning for zero/singular or mildly near-singular finite
covariances at moderate scales, but it does not scale with covariance
magnitude: at large scales an absolute $\epsilon_0$ jitter can round away, and
severe float32 cancellation can still leave $\hat P + \epsilon_0 I$ indefinite
and make Cholesky non-finite. There is no general positive-definiteness
guarantee, adaptive eigenvalue floor, or fallback, and bits already lost in the
packed moment are not recovered.

**Properties.** With uniform strictly positive weights $w_j = 1/(2M)$:

- **Exact 1st and 2nd moments:** $\sum_j w_j X_j = m$ exactly, and
  $\sum_j w_j (X_j - m)(X_j - m)^\mathsf{T} = \frac{1}{M} L H^\mathsf{T} H L^\mathsf{T} = \tilde P$
  (exact for all affine maps and for the mean of all quadratic maps). Thus,
  both layouts represent a recovered covariance $\tilde P$, not necessarily
  the original un-reconstructed $P$: for full MVN $\tilde P$ includes the
  second fixed $\epsilon_0 I$ Cholesky jitter, while diagonal MVN has no
  Cholesky jitter but still uses unpack's recovered diagonal variances and
  absolute floor.
- **Exact odd central moments:** all odd central moments vanish by $\pm H$
  symmetry.
- **Dimension-invariant spread and off-diagonal 4th moments:** every coordinate
  satisfies $|u_{j,k}| = 1$ (eliminating $\sqrt{D}$ axial straddling while
  preserving the Gaussian sphere radius $\|u_j\|_2 = \sqrt{D}$), and all
  off-diagonal 4th moments match the Gaussian value
  ($\sum_j w_j u_{j,k}^2 u_{j,\ell}^2 = 1$ for $k \neq \ell$, vs. $0$ for UT).
- **Guaranteed PSD and conditioning:** every moment-space average is a convex
  combination with uniform weights, guaranteeing PSD predictive covariances and
  zero float32 weight cancellation.

**Caveats.** Marginal 4th moments satisfy $\sum_j w_j u_{j,k}^4 = 1$ (bounded
$O(1)$ sub-kurtosis vs. Gaussian $3$ and UT's $O(D)$ over-kurtosis). As with
any $O(D)$-point Hadamard design, 4-way Walsh-dependent coordinate products
satisfy $\sum_j w_j u_{j,a} u_{j,b} u_{j,c} u_{j,d} = 1 \neq 0$ (matching all
4th moments with positive weights requires $\Omega(D^2)$ points), the point set
inherits the coordinate ordering of the Cholesky factor $L$, and the point
count jumps up to $4D - 4$ when $D \ge 2$ is just above a power of 2.

`mc_size` is ignored when `use_sigma_points=True`. Non-finite per-point
predictive moments are excluded and the remaining positive weights are
renormalized; if no valid point remains, the predictive moment is non-finite.

### Step 2 — Variational Update (Eq 13)

Conjugate Bayes' rule in natural parameter space:

```
λ_t = λ̄_t + λ̃_t
```

Simply adds the pseudo-observation natural parameters to the predictive
natural parameters. Exact because pseudo-observations are conjugate
Gaussian potentials.

## Smoothing as Filtering (Key Insight)

Rather than running a separate backward pass, XFADS defines each
pseudo-observation to depend on **current and future** data (Eq 15):

```
p(ỹ_t | z_t) ∝ exp(λ̃_ϕ(y_{t:T})^T T(z_t))
```

Then filtered marginals approximate smoothed marginals:
`π(z_t) ≈ p(z_t | y_{1:T})`.

This yields the approximate ELBO (Eq. 17):

$$
\widehat{\mathcal{L}}(\pi) = \sum_{t=1}^T \Big[\,\mathbb{E}_{\pi_t}[\log p(y_t \mid z_t)] - \operatorname{KL}\!\big(\pi(z_t) \parallel \bar{\pi}(z_t)\big)\,\Big],
$$

where $\bar{\pi}(z_1) = p(z_1)$ is the initial-state prior (`model.prior_natural()`) and $\bar{\pi}(z_t)$ for $t \ge 2$ is the one-step predictive distribution. Both $\pi(z_t)$ and $\bar{\pi}(z_t)$ are Gaussian, so the KL term is analytic; in code, `batch_loss` minimizes the per-step mean `-jnp.mean(batch_elbo(...))` across batch and time.

## Encoder Architecture (Eqs 18-21)

The pseudo-observation parameters decompose into two additive components:

```
λ̃_t = α_t + β_{t+1}
```

Code indexing convention:
- The implementation shifts the backward natural-parameter tensor by one step
  (`b[:, t]` summarizes strictly future `a[:, t+1:T]`, with exact zero natural
  update `b[:, T-1] = 0`), directly matching paper `β_{t+1}` and `β_{T+1} = 0`
  in both `smooth` and `causal` modes.

- **Alpha (local encoder)**: `α_t = NN(y_t)` — feedforward, captures
  instantaneous information from current observation
- **Beta (backward encoder)**: GRU running backward in time over strictly future
  alpha outputs `a_{1:T}`; `XFADS` encodes `a[:, 1:]` directly and appends
  `b_{T-1} = 0` so `b_t` summarizes strictly future context `a_{t+1:T}`

**Low-rank structure** (Eq 19, optional in this codebase): With
`MVN(dim, rank=r)` where `r < dim`, encoders emit compact low-rank updates:

```
α_t = [a_t; A_t A_tᵀ]     where A_t ∈ ℝ^{L×r_α}
β_t = [b_t; B_t B_tᵀ]     where B_t ∈ ℝ^{L×r_β}
```

Combined: `K_t = [A_t, B_t] ∈ ℝ^{L×r}` with `r = r_α + r_β`.

With default `MVN`, encoder outputs are dense full-parameter updates.

**Missing data**: `XFADS.__call__` derives observation masks once at the call
boundary and passes them to `encode_alpha` and `encode_beta`. Setting
`α_t = 0` when `y_t` is missing avoids updating the filtering prior at step
`t`. For trailing missing suffixes (where no valid observations exist strictly
after `t`), `BetaEncoder` holds its reverse-GRU state at `h_0` and `encode_beta`
sets `β_t = 0`, so trailing `NaN` forecast/padding steps leave the observed
prefix invariant and produce pure prior rollouts (`α_t = β_t = 0`). Interior
missing steps remain active in the reverse GRU so elapsed time across gaps is
preserved.

## Efficient Implementation

The low-rank structure enables `O(L(Sr + S² + r²))` per time step instead
of `O(L³)`:

- **Prediction**: `P̄_t = M̄_c M̄_cᵀ + Q` — never materialized; Woodbury
  identity for `P̄⁻¹` operations (Eq 50)
- **Update**: `P⁻¹_t = P̄⁻¹_t + K_t K_tᵀ` — structured via Cholesky of
  `r×r` matrix `Υ_t` (Eq 52)
- **Sampling**: Uses Cong et al. trick (Eq 49) to sample without
  materializing `P_t`
- **KL**: Log-determinant and trace computed via low-rank factors (App C.1)

In this repository, those structured linear algebra optimizations are not yet
the default compute path; see parity notes below.

## Causal Inference Network (Eq 29)

Alternative recursion that produces filtering distributions as a byproduct:

```
λ_t = F_θ(λ_{t-1} - β_t) + α_t + β_{t+1}
```

where `λ̆_t = λ_t - β_{t+1}` gives causal (filtering) estimates
`π̆(z_t) ≈ p(z_t | y_{1:t})`.

With the code indexing convention (`b_t ↔ β_{t+1}`), this is tracked as:
`λ_t = λ̆_t + b_t` and `λ̆_t = λ_t - b_t`.

In this codebase, inference-mode semantics are:

- `mode="filter"`: alpha-only filtering (`λ̆_t`); no `beta_encoder` is constructed
- `mode="smooth"`: additive-site filtering (`alpha + beta`)
- `mode="causal"`: alpha-only filtering for `λ̆_t`, reconstructed smoothing
  natural parameters `λ_t = λ̆_t + b_t` (with strictly future `b_t`, `b_{T-1} = 0`),
  and predictive moments `moment_p` propagated in parallel from the reconstructed
  smoothing posterior `moment[:-1]` so the ELBO KL pairs `π_t` with
  `E_{π_{t-1}}[p(z_t | z_{t-1})]`. Both the filtering recursion and the
  parallel prediction split the **same** base key into `T - 1` per-step keys
  (`jax.random.split(key, T - 1)`), and step `t` consumes subkey `t` in both
  paths. When transition propagation is stochastic (e.g. Monte Carlo via
  `MVN(use_sigma_points=False)`), this unified pre-split key schedule reuses
  the exact per-step propagation key consumed by filtering. This
  common-random-number coupling makes zero-site causal `nature` and `moment`
  outputs match `filter` exactly and `moment_p` match up to float32
  `vmap`-vs-`scan` reduction roundoff, instead of injecting independent Monte
  Carlo noise into the KL term; deterministic sigma points ignore keys, so
  their predictions are unaffected.

### Practical Mode API

All modes return the same tuple from `XFADS.__call__`:

`(natural_params, moment_params, predictions)`

with shapes `(N, T, param_dim)`, `(N, T, param_dim)`, `(N, T, param_dim)`.

| Mode | Encoder sites used | `natural_params` meaning |
|------|--------------------|--------------------------|
| `filter` | `alpha` | filtering natural parameters (`λ̆_t`) |
| `smooth` | `alpha + beta` | smoothing-side natural parameters (`λ_t`) |
| `causal` | `alpha`, `beta` | reconstructed smoothing natural parameters (`λ_t = λ̆_t + b_t`) |
| `nofilt` | custom encoder | posterior moments set directly from encoder outputs; no filtering recursion |

## NOFILT inference

`mode="nofilt"` bypasses the sequential filtering recursion. A user-defined
encoder maps each observation to a latent point estimate. The framework wraps
the estimate as a small-covariance approximation, computes dynamics predictions
in parallel using the same pre-split key schedule, and uses the same
three-value forward contract as the filtering modes:

```python
natural, moment, predictive_moment = model(t, y, u, c, key=key)
```

The encoder is responsible for defining the latent coordinates. No beta encoder
is constructed, and dynamics are trained through the predictive objective
rather than through a filtering recursion. The approximation must support
packing a point and covariance into its moment representation; the covariance
scale is an explicit inference setting. This mode is useful for pretrained
representations such as PCA or autoencoders, but the semantics are general.

## End-to-End Learning (Algorithm 1)

```
while not converged:
    # Backward pass: encode observations into strictly future sites
    for t = 1 to T:
        α_t = NN(y_t)
    b_T = 0
    for t = T-1 down to 1:
        b_t = S2S(b_{t+1}, α_{t+1})   # b_t ↔ paper β_{t+1}, summarizes α_{t+1:T}
        k_t = a_t + b_t;  K_t = [A_t, B_t]
    k_T = a_T;  K_T = [A_T, 0]

    # Forward pass: variational filtering (Algorithm 2)
    z_{1:T}, m_{1:T}, m̄_{1:T}, Υ_{1:T} = filter(k_{1:T}, K_{1:T})

    # ELBO (built-in Gaussian and Poisson GLM likelihoods evaluate E_{π_t}[log p(y_t | z_t)] analytically)
    L̂ = Σ_t [ E_{π_t}[log p(y_t | z_t)] - KL(π_t || π̄_t) ]

    # Gradient step on all parameters
    (ϕ, θ, ψ) ← (ϕ, θ, ψ) - ∇L̂
```

## Implementation Parity

For implementation parity, consistency notes, and known deviations from
arXiv:2403.01371, see:

- [`paper_parity_2403_01371.md`](paper_parity_2403_01371.md)
