# Parity Review: arXiv:2403.01371 (XFADS)

Reference paper: Dowling, Zhao, Park (2024), *eXponential FAmily Dynamical Systems (XFADS)*, arXiv:2403.01371.

This document evaluates implementation parity between the paper and this codebase.

Legend:
- `MATCH`: behavior is implemented consistently with the paper's method.
- `PARTIAL`: core idea is present, but with constraints/simplifications.
- `MISMATCH`: paper feature/claim is absent or materially different.

## Parity Matrix

| Paper component | Status | Code evidence | Notes |
|---|---|---|---|
| Variational filtering recursion (predict + additive natural update) | `MATCH` | `src/jaxfads/core.py` (`propagate_transition_points`, `_site_filter`) | Implements Eq. 12 predictive moment propagation (defaulting to deterministic symmetric Hadamard sigma points in `MVN`; Monte Carlo via `use_sigma_points=False`) and Eq. 13 additive natural update. |
| Exponential-family natural/moment parameterization for Gaussian approx | `MATCH` | `src/jaxfads/distributions/mvn.py` (`unpack`, `natural_to_moment`, `moment_to_natural`) | Uses Gaussian sufficient-statistics representation and conversions between natural and moment forms. |
| Approximate ELBO (expected log-likelihood minus KL to predictive) | `MATCH` | `src/jaxfads/vi.py` (`elbo`); `src/jaxfads/training/trainer.py` (`batch_loss`, `beta_schedule`) | Matches Eq. 17 structure; trainer supports KL warmup via an optax schedule built from `conf.kl_warmup_steps` and passed as the `beta` KL weight to `batch_loss`. |
| Alpha/Beta encoder architecture for pseudo-observation parameters | `MATCH` | `src/jaxfads/encoders.py` (`AlphaEncoder`, `BetaEncoder`); `src/jaxfads/smoother.py` (`XFADS.__call__`) | Feedforward alpha + reverse-time recurrent beta, then additive composition into update sites. |
| Missing-observation handling via zero update | `MATCH` | `src/jaxfads/smoother.py` (`XFADS.__call__`) | Non-finite observations are masked and produce zero local update. |
| Low-rank pseudo-observation parameter output from encoders | `PARTIAL` | `src/jaxfads/distributions/mvn.py` (`MVN.free_to_natural`) | Unified via `MVN(dim, rank=r)`, but `h` is emitted independently of `J` (see detail below). Paper Eq. 19 couples them via `h = Kᵀb`, `J = KᵀK`. |
| Low-rank structured linear algebra complexity claims (Woodbury/Cholesky pipeline) | `MISMATCH` | `src/jaxfads/distributions/mvn.py` (`natural_to_moment`, `moment_to_natural`, `unpack`, `kl`) | Current inference/kl/sample paths materialize full covariance/precision operations (TFP full-cov + dense solves), so paper's scalable structured complexity is not realized end-to-end. |
| Streaming/causal inference recursion (paper Eq. 29 family) | `MATCH` | `src/jaxfads/core.py` (`causal`), `src/jaxfads/smoother.py` (`mode="causal"` branch) | Implemented as alpha-only filtering for `λ̆_t`, reconstruction `λ_t = λ̆_t + b_t` with strictly future `b_t` (`b_{T-1} = 0`, matching paper `β_{t+1}`, `β_{T+1} = 0`), and parallel predictive moments propagated from the reconstructed posterior for the ELBO KL term. The API also exposes `mode="filter"` for alpha-only filtering output directly. |
| Generative-model parameter learning strategy (θ, ψ, including state-noise `Q_θ` and the observation model's own noise) | `PARTIAL` | `src/jaxfads/training/trainer.py` (`train`, `DEFAULT_TRAINER_CONFIG`, `eqx.filter_value_and_grad`) | The paper adopts VAE-style joint gradient-based training of θ/ψ/φ via stochastic backpropagation rather than classical vEM. This codebase supports pure joint gradient descent via `model_transformations: []`, while `DEFAULT_TRAINER_CONFIG` enables closed-form `gaussian_observation` (`R`) and `mvn_noise` (`Q`) post-optimizer transforms by default (see Documented Extensions below). |

## Consistency Details

- The central VI algorithmic loop is consistent: encoder-derived pseudo-observation parameters are added in natural space after predictive-moment propagation.
- The code keeps the paper's exponential-family framing explicit (`Approx` abstraction + Gaussian natural/moment mechanics).
- The training objective uses the same ELBO decomposition with optional annealing.

## Inconsistency Details

- The paper's major scalability contribution (structured low-rank matrix identities through filtering and KL computation) is not implemented as the main compute path.
- The low-rank encoder parameterization (`MVN(dim, rank=r)`) is a compact layer, but downstream operations still use dense Gaussian algebra.
- Indexing convention: `XFADS` shifts the natural-parameter beta sequence by one step (`b[:, t]` summarizes strictly future `a[:, t+1:T]` with `b[:, T-1] = 0`), directly matching paper `β_{t+1}` and `β_{T+1} = 0`.
- The unified `free_to_natural` emits `h` independently of `J = diag(softplus(d)) + L Lᵀ`. Paper Eq. 19 constrains the linear natural parameter via `h = Kᵀb` so that both `h` and `J = KᵀK` are determined by the same low-rank factor `K` and shift `b`. The current implementation decouples them: the encoder emits `h` as a free vector and constructs `J` separately from a diagonal baseline plus `L Lᵀ`. This gives the encoder strictly more degrees of freedom per update site; the diagonal baseline also prevents unbounded posterior means (`J⁻¹h` stays bounded even when `L ≈ 0`).

## Documented Extensions Beyond the Paper

These are opt-in or default library capabilities not claimed by the paper --
listed separately from Inconsistency Details above so they aren't mistaken for
gaps or failures to replicate the paper's method.

- **Deterministic symmetric Hadamard sigma points (`MVN(use_sigma_points=True)`)**:
  while the paper evaluates Eq. 12 via Monte Carlo sampling (Eq. 22, available
  via `MVN(use_sigma_points=False)`), `MVN` defaults to deterministic symmetric
  Hadamard sigma points ($2M = 2 \cdot 2^{\lceil\log_2 D\rceil}$ points with
  uniform positive weights $1/(2M)$). This avoids both low-`mc_size` sampling
  variance/rank deficiency and the $O(D)$ axial straddling (or negative-weight
  indefiniteness) of $2D+1$ unscented-transform rules in high $D$; see
  `docs/algorithm.md#mvn-symmetric-hadamard-sigma-points`.
- **Closed-form, non-SGD updates for observation noise (`R`) and
  transition/process noise (`Q`)**: the trainer-owned
  `GaussianObservationMstep` and `MVNNoiseMstep` provide an opt-in alternative
  to the paper's joint-gradient-descent treatment of `R`/`Q`. `R` and `Q` are
  independently selected through
  `train(..., model_transformations=...)`; Q initialization and prior
  shrinkage are owned by `MVNNoiseMstep(q_scale=..., q_prior_fraction=...)`.
  This is
  narrower than the classical vEM the paper considers and rejects: only
  `R`/`Q` are ever updated this way, never `θ`/`ψ`/`φ` as a whole, and
  gradient descent on the remaining parameters continues throughout
  (`Q`, in particular, stays "in the loss" while the transform updates its
  stored value after the optimizer step, rather than decoupling the dynamics
  objective as a literal generative-model-only M-step would).
- **Motivation, not paper fidelity**: these mechanisms exist because
  joint gradient descent on `R`/`Q` was empirically found to have real
  failure modes in this codebase's own testing -- a Heywood-case
  degeneracy for `R` (a component's fitted covariance reaching the
  numerical floor while its true residual variance was ~10⁶x larger, a
  known failure mode of factor-analysis-structured joint MLE, addressed by
  model-free lag-1/2 nugget initialization in `Gaussian.initialize` and the
  trainer's Gaussian observation transform) and, for `Q`, an empirically
  dominant overestimation tendency under joint MLE addressed by the exact
  Gaussian EM/MM update in `MVNNoiseMstep` (default `q_scale=0.01,
  q_prior_fraction=0.0`). The paper does not report or address
  either failure mode; these mechanisms are this codebase's own response
  to them, not a paper-parity gap.

## Overall Assessment

Implementation parity is strong for the core XFADS variational filtering objective, encoder-driven pseudo-observation inference, Eq. 29 causal recursion, and the paper's own choice of joint gradient-based (not classical vEM) parameter learning; the remaining major gap is the paper's scalability-focused structured linear algebra path. This codebase additionally offers opt-in, closed-form `R`/`Q` update mechanisms beyond anything the paper describes (see Documented Extensions above), motivated by failure modes found in this codebase's own testing, not by a paper claim.
