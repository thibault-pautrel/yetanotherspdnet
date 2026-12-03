"""
Tests for the variants of BatchNormSPDMeanMultivariateVariance:
"sqrt" full mode (square-root form of an online covariance estimate), running covariance update,
and the symmetrized Kullback-Leibler return map.
"""

import pytest
import torch
from torch.testing import assert_close

import yetanotherspdnet.nn.batchnorm as batchnorm
from utils import is_spd
from yetanotherspdnet.functions.covariance import SampleCovariance
from yetanotherspdnet.functions.spd_geometries.kullback_leibler_symmetrized import (
    SymmetrizedKullbackLeiblerExpCoordinates,
    geometric_arithmetic_harmonic_mean,
    symmetrized_kullback_leibler_exp_coordinates,
    symmetrized_kullback_leibler_fisher_vector_affine_invariant_coordinates,
)
from yetanotherspdnet.functions.spd_geometries.affine_invariant import (
    affine_invariant_log_coordinates,
)
from yetanotherspdnet.functions.spd_linalg import (
    inv_sqrtm_SPD,
    sqrtm_SPD,
    sym_coordinates_to_matrix,
    sym_matrix_to_coordinates,
)
from yetanotherspdnet.random.spd import random_SPD

MEANS = [
    ("affine_invariant", {"n_iterations": 30}),
    ("log_euclidean", None),
    ("geometric_arithmetic_harmonic", None),
]
VARIANTS = [
    # (tensor_format, tensor_full_mode)
    ("diagonal", "ledoit_wolf"),
    ("full", "ledoit_wolf"),
    ("full", "adaptive"),
    ("full", "sqrt"),
]


@pytest.fixture(scope="module")
def dtype():
    return torch.float64


@pytest.fixture(scope="function")
def generator():
    generator = torch.Generator()
    generator.manual_seed(777)
    return generator


def make_layer(n_features, mean, mode, variant, momentum=0.1, **kwargs):
    tensor_format, tensor_full_mode = variant
    return batchnorm.BatchNormSPDMeanMultivariateVariance(
        n_features,
        mean[0],
        mean[1],
        momentum=momentum,
        norm_and_bias_mode=mode,
        tensor_format=tensor_format,
        tensor_full_mode=tensor_full_mode,
        dtype=torch.float64,
        **kwargs,
    )


class TestSymmetrizedKullbackLeiblerReturnMap:
    @pytest.mark.parametrize("fun", ["plain", "autograd"])
    def test_inverse_of_fisher_vectors(self, fun, generator, dtype):
        exp_fun = (
            symmetrized_kullback_leibler_exp_coordinates
            if fun == "plain"
            else SymmetrizedKullbackLeiblerExpCoordinates
        )
        n_features = 5
        X = random_SPD(n_features, 20, cond=100, dtype=dtype, generator=generator)
        G = random_SPD(n_features, 1, cond=10, dtype=dtype, generator=generator)
        z = symmetrized_kullback_leibler_fisher_vector_affine_invariant_coordinates(X, G)
        assert_close(exp_fun(z, G), X)
        # any coordinates are mapped to SPD matrices with these Fisher vectors
        z = 3 * torch.randn(20, n_features * (n_features + 1) // 2, generator=generator, dtype=dtype)
        Y = exp_fun(z, G)
        assert is_spd(Y)
        assert_close(
            symmetrized_kullback_leibler_fisher_vector_affine_invariant_coordinates(Y, G), z
        )


class TestSymmetrizedKullbackLeiblerClosedForm:
    def test_asinh_formula(self, generator, dtype):
        """Return map = G^{1/2} exp(asinh(Z)) G^{1/2}, computed independently
        with an eigendecomposition of Z"""
        n_features = 5
        G = random_SPD(n_features, 1, cond=10, dtype=dtype, generator=generator)
        z = 2 * torch.randn(30, n_features * (n_features + 1) // 2, generator=generator, dtype=dtype)
        Z = sym_coordinates_to_matrix(z, n_features)
        w, U = torch.linalg.eigh(Z)
        M = U @ torch.diag_embed(torch.exp(torch.asinh(w))) @ U.transpose(-2, -1)
        G_sqrt = sqrtm_SPD(G)[0]
        expected = G_sqrt @ M @ G_sqrt
        assert_close(symmetrized_kullback_leibler_exp_coordinates(z, G), expected)
        assert_close(SymmetrizedKullbackLeiblerExpCoordinates(z, G), expected)

    def test_retraction(self, generator, dtype):
        """R_G(xi) = exp_coordinates(svec(G^{-1/2} xi G^{-1/2}), G) = G + xi + O(|xi|^2),
        and the Fisher vectors agree with the AI logarithm to first order"""
        n_features = 4
        G = random_SPD(n_features, 1, cond=10, dtype=dtype, generator=generator)
        xi = torch.randn(n_features, n_features, generator=generator, dtype=dtype)
        xi = (xi + xi.T) / 2
        G_inv_sqrt = inv_sqrtm_SPD(G)[0]
        for t in (1e-3, 1e-4):
            z = sym_matrix_to_coordinates(G_inv_sqrt @ (t * xi) @ G_inv_sqrt)
            R = symmetrized_kullback_leibler_exp_coordinates(z, G)
            assert torch.linalg.norm((R - G) / t - xi) < 10 * t * torch.linalg.norm(xi)
            ai = affine_invariant_log_coordinates(R, G)
            skl = symmetrized_kullback_leibler_fisher_vector_affine_invariant_coordinates(R, G)
            assert torch.linalg.norm(skl - ai) < 10 * t**2 * torch.linalg.norm(ai) / t


class TestMultivariateVariants:
    @pytest.mark.parametrize("mean", MEANS)
    @pytest.mark.parametrize("mode", ["whitening", "parallel_transport"])
    @pytest.mark.parametrize("variant", VARIANTS)
    def test_forward_backward_eval(self, mean, mode, variant, generator, dtype):
        n_features, n_matrices = 4, 16
        layer = make_layer(n_features, mean, mode, variant)
        for _ in range(3):
            X = random_SPD(n_features, n_matrices, cond=100, dtype=dtype, generator=generator)
            X.requires_grad = True
            output = layer(X)
            assert output.shape == X.shape
            assert is_spd(output)
            output.norm().backward()
            assert X.grad is not None and torch.isfinite(X.grad).all()
            for p in layer.parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all()
        layer.eval()
        with torch.no_grad():
            assert is_spd(layer(X))

    @pytest.mark.parametrize("mean", MEANS)
    @pytest.mark.parametrize("variant", VARIANTS)
    def test_backward_through_batch_statistics(self, mean, variant, generator, dtype):
        """In training, the normalization tensor depends on the batch (gradients flow through it)"""
        n_features, n_matrices = 3, 20
        layer = make_layer(n_features, mean, "parallel_transport", variant)
        for _ in range(2):
            X = random_SPD(n_features, n_matrices, cond=10, dtype=dtype, generator=generator)
            X.requires_grad = True
            (_, tensor), _, _ = layer._get_norm_parameters(X)
            (grad,) = torch.autograd.grad(tensor.sum(), X)
            assert torch.linalg.norm(grad) > 1e-8
            with torch.no_grad():
                layer(X)

    @pytest.mark.parametrize("mode", ["whitening", "parallel_transport"])
    def test_running_covariance_is_an_average(self, mode, generator, dtype):
        """With the same batch at every step, the running covariance converges to the batch one"""
        n_features, n_matrices = 3, 40
        layer = make_layer(
            n_features, MEANS[0], mode, ("full", "ledoit_wolf"), momentum=0.5
        )
        X = random_SPD(n_features, n_matrices, cond=10, dtype=dtype, generator=generator)
        with torch.no_grad():
            for _ in range(100):
                layer(X)
            G = layer.running_mean
            target = layer.var_fun(layer.fisher_vec_fun(X, G))
        assert_close(layer.running_covTensor, target)

    @pytest.mark.parametrize("variant", VARIANTS)
    def test_skl_output_mean(self, variant, generator, dtype):
        """With the SKL return map, the outputs have mean Covbias in training"""
        n_features, n_matrices = 4, 30
        layer = make_layer(n_features, MEANS[2], "parallel_transport", variant)
        with torch.no_grad():
            layer.Covbias = random_SPD(n_features, 1, cond=10, dtype=dtype, generator=generator)
            X = random_SPD(n_features, n_matrices, cond=100, dtype=dtype, generator=generator)
            output = layer(X)
        assert_close(geometric_arithmetic_harmonic_mean(output), layer.Covbias)


class TestSquareRootForm:
    def test_rank_k_factor_gradcheck(self, dtype):
        """f(V^T V) has a correct backward, also with repeated zero eigenvalues (n > rank)"""
        V = torch.randn(6, 9, dtype=dtype, generator=torch.Generator().manual_seed(0))
        G = (V.T @ V).requires_grad_()
        assert torch.autograd.gradcheck(
            lambda g: batchnorm._RankKInvSqrtFactor.apply((g + g.T) / 2, 0.3), (G,)
        )

    def test_rank_k_step_is_exact(self, dtype):
        """If X C X^T = I, the step whitens (1 - s) C + s S^T S / n exactly"""
        g = torch.Generator().manual_seed(1)
        X = torch.randn(10, 10, dtype=dtype, generator=g)
        S = torch.randn(7, 10, dtype=dtype, generator=g)
        C = torch.linalg.inv(X.T @ X)
        Y = batchnorm._rank_k_sqrt_step(X, S, 0.3)
        assert_close(Y @ (0.7 * C + 0.3 * S.T @ S / 7) @ Y.T, torch.eye(10, dtype=dtype))

    @pytest.mark.parametrize("mean", MEANS)
    @pytest.mark.parametrize("mode", ["whitening", "parallel_transport"])
    def test_sqrt_whitens_online_covariance(self, mean, mode, generator, dtype):
        """The "sqrt" matrices whiten exactly the online covariance estimate, computed here
        directly: training (1 - a) T(C) + a C_batch, running (1 - s) T(C) + s T(C_batch),
        with the warm-up steps s = max(momentum, 1 / (b + n0))"""
        n_features, n_matrices = 3, 5  # batch covariance of rank 4 < dim = 6
        layer = make_layer(n_features, mean, mode, ("full", "sqrt"), momentum=0.05)
        a = layer.tensor_adaptive_momentum
        T = layer.transport_tensor_fun
        eye = torch.eye(layer.dim, dtype=dtype)
        with torch.no_grad():
            for b in range(20):
                X = random_SPD(n_features, n_matrices, cond=20, dtype=dtype, generator=generator)
                (mean_t, W), (mean_b, S), _ = layer._get_norm_parameters(X)
                cov_b = S.T @ S / n_matrices
                if b == 0:
                    C, G = torch.diagonal(cov_b).mean() * eye, mean_b
                assert_close(W @ ((1 - a) * T(C, G, mean_b) + a * cov_b) @ W.T, eye)
                layer._update_running_parameters((mean_t, W), (mean_b, S))
                layer.training_step += 1
                s = max(layer.momentum, 1 / (b + 1 + layer.prior_batches))
                G_new = layer.running_mean
                C = (1 - s) * T(C, G, G_new) + s * T(cov_b, mean_b, G_new)
                G = G_new
                W = layer.running_whiteTensor
                assert_close(W @ C @ W.T, eye, rtol=1e-8, atol=1e-8)
