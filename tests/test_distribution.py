import chex
import pytest
import tensorflow_probability.substrates.jax.distributions as tfp
from jax import numpy as jnp
from jax import random as jrnd

from jaxfads.base import Approx
from jaxfads.constraints import _EPS
from jaxfads.distributions import MVN

# rank=0 → diagonal, rank=dim → full
_RANK_CASES = [(4, 4), (4, 0)]  # (dim, rank)


def _random_pd(key, dim: int, jitter: float = 1e-1) -> jnp.ndarray:
    A = jrnd.normal(key, (dim, dim))
    return A @ A.T + jitter * jnp.eye(dim)


def _random_diag_pd(key, dim: int, jitter: float = 1e-1) -> jnp.ndarray:
    v = jrnd.uniform(key, (dim,), minval=jitter, maxval=1.0 + jitter)
    return jnp.diag(v)


def _random_cov(key, dim: int, rank: int):
    return _random_pd(key, dim) if rank > 0 else _random_diag_pd(key, dim)


def _cancelled_full_moment():
    mvn = MVN(dim=3, rank=3)
    mean = jnp.array([37.3, -181.7, 243.1], dtype=jnp.float32)
    cov = (
        jnp.array(
            [
                [1.0, 0.9, 0.8],
                [0.9, 1.0, 0.85],
                [0.8, 0.85, 1.0],
            ],
            dtype=jnp.float32,
        )
        * 1e-3
    )
    return mvn, mean, cov, mvn.pack(mean, cov)


@pytest.mark.parametrize("dim,rank", [(1, 1), (1, 0), (4, 4), (4, 0)])
def test_param_size(dim, rank):
    mvn = MVN(dim=dim, rank=rank)
    expected = (dim + dim * dim) if rank > 0 else (2 * dim)
    assert mvn.param_size() == expected


@pytest.mark.parametrize("dim,rank", _RANK_CASES)
def test_pack_unpack_roundtrip(dim, rank):
    mvn = MVN(dim=dim, rank=rank)
    mean = jrnd.normal(jrnd.key(0), (dim,))
    cov = _random_cov(jrnd.key(1), dim, rank)

    moment = mvn.pack(mean, cov)
    mean_rt, cov_rt = mvn.unpack(moment)
    chex.assert_trees_all_close(mean_rt, mean, atol=1e-6)
    chex.assert_trees_all_close(cov_rt, cov, atol=1e-5)


@pytest.mark.parametrize("dim,rank", _RANK_CASES)
def test_natural_moment_roundtrip(dim, rank):
    mvn = MVN(dim=dim, rank=rank)
    mean = jrnd.normal(jrnd.key(0), (dim,))
    cov = _random_cov(jrnd.key(1), dim, rank)
    moment = mvn.pack(mean, cov)

    natural = mvn.moment_to_natural(moment)
    moment_rt = mvn.natural_to_moment(natural)

    mean_rt, cov_rt = mvn.unpack(moment_rt)
    chex.assert_trees_all_close(mean_rt, mean, atol=1e-4)
    chex.assert_trees_all_close(cov_rt, cov, atol=1e-4)


@pytest.mark.parametrize("dim,rank", _RANK_CASES)
def test_free_canon_roundtrip(dim, rank):
    mvn = MVN(dim=dim, rank=rank)
    loc = jrnd.normal(jrnd.key(0), (dim,))

    if rank > 0:
        chol_free = jrnd.normal(jrnd.key(1), (dim, dim))
        free = jnp.concatenate((loc, chol_free.ravel()))
    else:
        chol_diag_free = jrnd.normal(jrnd.key(1), (dim,))
        free = jnp.concatenate((loc, chol_diag_free))

    canon = mvn.free_to_canon(free)
    free_rt = mvn.canon_to_free(canon)
    canon_rt = mvn.free_to_canon(free_rt)

    # Tolerance is relaxed because the precision parameterization involves
    # two matrix inversions per roundtrip leg, accumulating float32 error.
    chex.assert_trees_all_close(canon.loc, canon_rt.loc, atol=1e-4)
    chex.assert_trees_all_close(canon.chol, canon_rt.chol, atol=1e-4)


@pytest.mark.parametrize("dim,rank", _RANK_CASES)
def test_free_from_kw(dim, rank):
    mvn = MVN(dim=dim, rank=rank)
    free = mvn.free_from_kw(scale=2.0)
    canon = mvn.free_to_canon(free)
    moment = mvn.canon_to_moment(canon)
    mean, cov = mvn.unpack(moment)

    chex.assert_trees_all_close(mean, jnp.zeros(dim), atol=1e-6)
    chex.assert_trees_all_close(cov, 2.0 * jnp.eye(dim), atol=1e-5)


@pytest.mark.parametrize("dim,rank", _RANK_CASES)
def test_predictive_moment_matches_closed_form(dim, rank):
    mvn = MVN(dim=dim, rank=rank)
    z = jrnd.normal(jrnd.key(0), (dim,))
    Q = _random_cov(jrnd.key(1), dim, rank)

    noise = mvn.pack(jnp.zeros(dim), Q)
    stats = mvn.predictive_moment(z, noise)

    expected = mvn.pack(z, Q)
    chex.assert_trees_all_close(stats, expected, atol=1e-6)


@pytest.mark.parametrize("dim,rank", _RANK_CASES)
def test_sampling_matches_moments(dim, rank):
    mvn = MVN(dim=dim, rank=rank)
    mean = jrnd.normal(jrnd.key(0), (dim,))
    cov = _random_cov(jrnd.key(1), dim, rank)
    moment = mvn.pack(mean, cov)

    samples = mvn.sample_by_moment(jrnd.key(2), moment, 10_000)
    chex.assert_shape(samples, (10_000, dim))
    chex.assert_tree_all_finite(samples)

    chex.assert_trees_all_close(jnp.mean(samples, axis=0), mean, atol=0.08)
    chex.assert_trees_all_close(jnp.cov(samples.T), cov, atol=0.2)


@pytest.mark.parametrize("dim,rank", _RANK_CASES)
def test_kl_matches_tfp(dim, rank):
    mvn = MVN(dim=dim, rank=rank)
    mean1 = jrnd.normal(jrnd.key(0), (dim,))
    mean2 = jrnd.normal(jrnd.key(2), (dim,))
    cov1 = _random_cov(jrnd.key(1), dim, rank)
    cov2 = _random_cov(jrnd.key(3), dim, rank)

    if rank > 0:
        expected = tfp.kl_divergence(
            tfp.MultivariateNormalFullCovariance(mean1, cov1),
            tfp.MultivariateNormalFullCovariance(mean2, cov2),
            allow_nan_stats=False,
        )
    else:
        expected = tfp.kl_divergence(
            tfp.MultivariateNormalDiag(mean1, scale_diag=jnp.sqrt(jnp.diag(cov1))),
            tfp.MultivariateNormalDiag(mean2, scale_diag=jnp.sqrt(jnp.diag(cov2))),
            allow_nan_stats=False,
        )

    moment1 = mvn.pack(mean1, cov1)
    moment2 = mvn.pack(mean2, cov2)

    chex.assert_trees_all_close(mvn.kl(moment1, moment2), expected, atol=1e-5)


# ---- Encoder free_to_natural tests ----


@pytest.mark.parametrize("rank", [0, 2, 3])
def test_encoder_free_to_natural_shapes_and_psd(rank):
    """free_to_natural produces correct-size natural params with PSD J."""
    dim = 3
    mvn = MVN(dim=dim, rank=rank)
    assert mvn.free_size() == 2 * dim + dim * rank

    free = jrnd.normal(jrnd.key(0), (mvn.free_size(),))
    natural = mvn.free_to_natural(free)
    chex.assert_shape(natural, (mvn.param_size(),))

    if rank > 0:
        J = jnp.reshape(natural[dim:], (dim, dim))
        chex.assert_trees_all_close(J, J.T, atol=1e-6)
        eigvals = jnp.linalg.eigvalsh(J)
        assert jnp.all(eigvals >= -1e-5)


def test_encoder_free_to_natural_diag_matches_softplus():
    """For rank=0, free_to_natural returns [h, softplus(d)]."""
    dim = 4
    mvn = MVN(dim=dim, rank=0)
    assert mvn.free_size() == 2 * dim

    free = jrnd.normal(jrnd.key(0), (mvn.free_size(),))
    natural = mvn.free_to_natural(free)

    from jaxfads.constraints import constrain_positive

    expected_h = free[:dim]
    expected_j = constrain_positive(free[dim:])
    chex.assert_trees_all_close(natural[:dim], expected_h, atol=1e-6)
    chex.assert_trees_all_close(natural[dim:], expected_j, atol=1e-6)


@pytest.mark.parametrize("rank", [0, 2, 5])
def test_encoder_free_zero_baseline_matches_across_ranks(rank):
    """At free=0, all ranks produce the same isotropic baseline precision."""
    dim = 5
    mvn = MVN(dim=dim, rank=rank)
    full = MVN(dim=dim, rank=dim)

    nat = mvn.free_to_natural(jnp.zeros((mvn.free_size(),)))
    full_nat = full.free_to_natural(jnp.zeros((full.free_size(),)))

    chex.assert_shape(nat, (mvn.param_size(),))
    # h should be zero (no mean shift at free=0)
    chex.assert_trees_all_close(nat[:dim], jnp.zeros(dim), atol=1e-8)
    # J diagonal should match full-rank baseline
    if rank > 0:
        chex.assert_trees_all_close(nat[dim:], full_nat[dim:], atol=1e-6)
    else:
        # diag: precision = softplus(0) per element
        from jaxfads.constraints import constrain_positive

        expected_j = constrain_positive(jnp.zeros(dim))
        chex.assert_trees_all_close(nat[dim:], expected_j, atol=1e-6)


def test_registry_lookup():
    assert Approx.get_subclass("MVN") is MVN


@pytest.mark.parametrize("dim,rank", _RANK_CASES)
def test_transition_points_sigma_points_shape_and_weights(dim, rank):
    """MVN(use_sigma_points=True).transition_points returns 2*2^ceil(log2(dim))
    symmetric Hadamard points with uniform positive weights matching mean and
    covariance exactly, for both diag (rank=0) and full (rank=dim) layouts."""
    mvn = MVN(dim=dim, rank=rank, use_sigma_points=True)
    mean = jrnd.normal(jrnd.key(0), (dim,))
    cov = _random_cov(jrnd.key(1), dim, rank)
    moment = mvn.pack(mean, cov)

    points, weights = mvn.transition_points(jrnd.key(2), moment, mc_size=4)

    expected_n = 2 * (1 << (dim - 1).bit_length())
    chex.assert_shape(points, (expected_n, dim))
    chex.assert_shape(weights, (expected_n,))
    chex.assert_trees_all_close(
        weights, jnp.full((expected_n,), 1.0 / expected_n), atol=1e-6
    )
    emp_mean = jnp.sum(weights[:, None] * points, axis=0)
    centered = points - emp_mean[None, :]
    emp_cov = jnp.einsum("k,ki,kj->ij", weights, centered, centered)
    chex.assert_trees_all_close(emp_mean, mean, atol=1e-5)
    chex.assert_trees_all_close(emp_cov, cov, atol=1e-4)


@pytest.mark.parametrize("dim,rank", _RANK_CASES)
def test_transition_points_explicit_mc_matches_base_contract(dim, rank):
    """MVN(use_sigma_points=False) (opt-out; MVN defaults to True) still
    reproduces the base class's plain Monte Carlo contract exactly:
    mc_size samples, uniform weights 1/mc_size."""
    mvn = MVN(dim=dim, rank=rank, use_sigma_points=False)
    mean = jrnd.normal(jrnd.key(0), (dim,))
    cov = _random_cov(jrnd.key(1), dim, rank)
    moment = mvn.pack(mean, cov)
    mc_size = 8

    points, weights = mvn.transition_points(jrnd.key(2), moment, mc_size)

    chex.assert_shape(points, (mc_size, dim))
    chex.assert_trees_all_close(weights, jnp.full((mc_size,), 1.0 / mc_size), atol=1e-8)


@pytest.mark.parametrize(
    "rank,expected_full,expected_diag",
    [
        (0, False, True),
        (2, True, False),
        (5, True, False),
    ],
)
def test_mvn_layout_properties(rank, expected_full, expected_diag):
    """Public rank / is_full / is_diagonal properties reflect MVN layout."""
    mvn = MVN(dim=5, rank=rank)
    assert mvn.rank == rank
    assert mvn.is_full is expected_full
    assert mvn.is_diagonal is expected_diag
    assert mvn == MVN(dim=5, rank=rank)
    assert hash(mvn) == hash(MVN(dim=5, rank=rank))
    assert mvn != MVN(dim=5, rank=0 if rank > 0 else 5)

    cov = _random_cov(jrnd.key(99), 5, rank)
    free = mvn.cov_to_free(cov)
    _, cov_rec = mvn.unpack(mvn.canon_to_moment(mvn.free_to_canon(free)))
    chex.assert_trees_all_close(cov_rec, cov, atol=1e-4)
    assert mvn.free_from_kw(scale=1.0).dtype == jnp.result_type(1.0)


def test_mvn_full_cholesky_stabilized_under_float32_cancellation():
    """Full MVN Cholesky paths stay finite when unpack cancels to non-PSD."""
    mvn, mean, _, moment = _cancelled_full_moment()

    points, weights = mvn.transition_points(jrnd.key(0), moment, mc_size=4)
    chex.assert_tree_all_finite(points)
    chex.assert_trees_all_close(
        jnp.sum(weights[:, None] * points, axis=0), mean, atol=1e-4
    )
    centered = points - mean
    emp_cov = jnp.einsum("k,ki,kj->ij", weights, centered, centered)
    assert float(jnp.min(jnp.linalg.eigvalsh(emp_cov))) >= -1e-6

    canon = mvn.moment_to_canon(moment)
    chex.assert_tree_all_finite(canon.chol)


def test_mvn_full_kl_stabilized_under_float32_cancellation():
    """Full MVN KL uses stabilized Cholesky and stays finite under cancellation."""
    mvn, mean, cov, moment = _cancelled_full_moment()

    self_kl = mvn.kl(moment, moment)
    assert bool(jnp.isfinite(self_kl))
    assert abs(float(self_kl)) < 1e-4

    other = mvn.pack(mean + jnp.array([1.0, -2.0, 0.5], dtype=jnp.float32), cov)
    cross_kl = mvn.kl(moment, other)
    assert bool(jnp.isfinite(cross_kl))
    assert float(cross_kl) >= -1e-5


def test_mvn_full_mc_sampling_stabilized_under_float32_cancellation():
    """Full MVN Monte Carlo sampling uses the stabilized Cholesky factor."""
    mvn, _, _, moment = _cancelled_full_moment()

    samples = mvn.sample_by_moment(jrnd.key(0), moment, mc_size=8)
    chex.assert_shape(samples, (8, 3))
    chex.assert_tree_all_finite(samples)


def test_mvn_natural_to_moment_consistent_damped_solve():
    """natural_to_moment uses the same damped precision for both mean and cov."""
    mvn = MVN(dim=2, rank=2)
    # Rank-1 singular precision matrix: undamped solve would produce NaN/Inf.
    h = jnp.array([1.0, -0.5])
    J = jnp.array([[1.0, 1.0], [1.0, 1.0]])
    mom = mvn.natural_to_moment(jnp.concatenate((h, J.ravel())))
    mean, cov = mvn.unpack(mom)
    chex.assert_tree_all_finite((mean, cov))
    chex.assert_trees_all_close(mean, (cov - _EPS * jnp.eye(2)) @ h, rtol=1e-4)
