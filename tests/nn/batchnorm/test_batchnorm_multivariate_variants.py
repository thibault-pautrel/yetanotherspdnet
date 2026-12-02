"""
Tests for the variants of BatchNormSPDMeanMultivariateVariance:
"online" and "direct" full modes, "online" diagonal mode, running covariance update,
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
from yetanotherspdnet.functions.spd_linalg import inv_sqrtm_SPD
from yetanotherspdnet.random.spd import random_SPD

MEANS = [
    ("affine_invariant", {"n_iterations": 30}),
    ("log_euclidean", None),
    ("geometric_arithmetic_harmonic", None),
]
VARIANTS = [
    # (tensor_format, tensor_full_mode, tensor_diagonal_mode)
    ("full", "online", "batch"),
    ("full", "direct", "batch"),
    ("diagonal", "ledoit_wolf", "online"),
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
    tensor_format, tensor_full_mode, tensor_diagonal_mode = variant
    return batchnorm.BatchNormSPDMeanMultivariateVariance(
        n_features,
        mean[0],
        mean[1],
        momentum=momentum,
        norm_and_bias_mode=mode,
        tensor_format=tensor_format,
        tensor_full_mode=tensor_full_mode,
        tensor_diagonal_mode=tensor_diagonal_mode,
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
    @pytest.mark.parametrize("mode", ["whitening", "parallel_transport"])
    def test_online_single_state(self, mean, mode, generator, dtype):
        """The running covariance is the training estimate, transported to the new running mean"""
        n_features, n_matrices = 3, 20
        layer = make_layer(n_features, mean, mode, ("full", "online", "batch"))
        for _ in range(3):
            X = random_SPD(n_features, n_matrices, cond=10, dtype=dtype, generator=generator)
            running_mean, running_cov = layer.running_mean.clone(), layer.running_covTensor.clone()
            first = layer.training_step == 0
            (mean_t, cov_t), (mean_b, cov_b), _ = layer._get_norm_parameters(X)
            if not first:
                expected = (1 - layer.momentum) * layer.transport_tensor_fun(
                    running_cov, running_mean, mean_t
                ) + layer.momentum * cov_b
                assert_close(cov_t, expected)
            with torch.no_grad():
                layer._update_running_parameters((mean_t, cov_t), (mean_b, cov_b))
            assert_close(
                layer.running_covTensor,
                layer.transport_tensor_fun(cov_t.detach(), mean_t, layer.running_mean),
            )
            layer.training_step += 1

    @pytest.mark.parametrize("mode", ["whitening", "parallel_transport"])
    def test_direct_fixed_point(self, mode, generator, dtype):
        """With the same batch at every step, the direct estimate converges to C_batch^{-1/2}"""
        n_features, n_matrices = 3, 40
        layer = make_layer(
            n_features, MEANS[0], mode, ("full", "direct", "batch"),
            momentum=0.5, tensor_direct_step=0.25,
        )
        X = random_SPD(n_features, n_matrices, cond=10, dtype=dtype, generator=generator)
        with torch.no_grad():
            for _ in range(300):
                layer(X)
            G = layer.running_mean
            S = layer.fisher_vec_fun(X, G)
            target = inv_sqrtm_SPD(SampleCovariance.apply(S))[0]
        assert_close(layer.running_invsqrtTensor, target, rtol=1e-6, atol=1e-8)

    @pytest.mark.parametrize("mode", ["whitening", "parallel_transport"])
    def test_running_covariance_is_an_average(self, mode, generator, dtype):
        """With the same batch at every step, the running covariance converges to the batch one"""
        n_features, n_matrices = 3, 40
        layer = make_layer(
            n_features, MEANS[0], mode, ("full", "ledoit_wolf", "batch"), momentum=0.5
        )
        X = random_SPD(n_features, n_matrices, cond=10, dtype=dtype, generator=generator)
        with torch.no_grad():
            for _ in range(100):
                layer(X)
            G = layer.running_mean
            target = layer.var_fun(layer.fisher_vec_fun(X, G))
        assert_close(layer.running_covTensor, target)

    @pytest.mark.parametrize("variant", [("full", "ledoit_wolf", "batch")] + VARIANTS)
    def test_skl_output_mean(self, variant, generator, dtype):
        """With the SKL return map, the outputs have mean Covbias in training"""
        n_features, n_matrices = 4, 30
        layer = make_layer(n_features, MEANS[2], "parallel_transport", variant)
        with torch.no_grad():
            layer.Covbias = random_SPD(n_features, 1, cond=10, dtype=dtype, generator=generator)
            X = random_SPD(n_features, n_matrices, cond=100, dtype=dtype, generator=generator)
            output = layer(X)
        assert_close(geometric_arithmetic_harmonic_mean(output), layer.Covbias)
