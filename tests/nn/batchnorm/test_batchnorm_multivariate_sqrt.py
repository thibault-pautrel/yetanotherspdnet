"""
Tests for the "sqrt" full mode of BatchNormSPDMeanMultivariateVariance and for the running covariance.
"""

import pytest
import torch
from torch.testing import assert_close

import yetanotherspdnet.nn.batchnorm as batchnorm
from utils import is_spd
from yetanotherspdnet.functions.covariance import sample_covariance
from yetanotherspdnet.functions.spd_linalg import sym_kron_coordinates_action
from yetanotherspdnet.random.spd import random_SPD


MEANS = [
    ("affine_invariant", {"n_iterations": 30}),
    ("log_euclidean", None),
    ("geometric_arithmetic_harmonic", None),
]


@pytest.fixture(scope="module")
def dtype():
    return torch.float64


@pytest.fixture(scope="function")
def generator():
    generator = torch.Generator()
    generator.manual_seed(777)
    return generator


def white_matrix(P, M):
    """Dense whitening matrix T_P M T_P^T of the "sqrt" mode"""
    M_P = sym_kron_coordinates_action(M, P)
    return sym_kron_coordinates_action(M_P.transpose(-2, -1), P).transpose(-2, -1)


def make_layer(n_features, mean, mode, full_mode, momentum=0.1, shrinkage=0.0):
    return batchnorm.BatchNormSPDMeanMultivariateVariance(
        n_features,
        mean[0],
        mean[1],
        momentum=momentum,
        norm_and_bias_mode=mode,
        tensor_format="full",
        tensor_full_mode=full_mode,
        tensor_shrinkage=shrinkage,
        dtype=torch.float64,
    )


@pytest.mark.parametrize("mean", MEANS)
@pytest.mark.parametrize("mode", ["whitening", "parallel_transport"])
def test_forward_backward_eval(mean, mode, generator, dtype):
    layer = make_layer(4, mean, mode, "sqrt")
    for _ in range(3):
        X = random_SPD(4, 16, cond=100, dtype=dtype, generator=generator)
        X.requires_grad = True
        output = layer(X)
        assert is_spd(output)
        output.norm().backward()
        assert torch.isfinite(X.grad).all()
        for p in layer.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()
    layer.eval()
    with torch.no_grad():
        assert is_spd(layer(X))


def test_factor_gradcheck(dtype):
    """f(Y^T Y) has a correct backward, also with repeated zero eigenvalues (n > rank)"""
    Y = torch.randn(6, 9, dtype=dtype, generator=torch.Generator().manual_seed(0))
    G = (Y.T @ Y).requires_grad_()
    assert torch.autograd.gradcheck(
        lambda g: batchnorm._RankKInvSqrtFactor.apply((g + g.T) / 2, 0.3), (G,)
    )


def test_update_is_exact(dtype):
    """If W C W^T = I, the update whitens (1 - w) C + w Cov(S) exactly"""
    g = torch.Generator().manual_seed(1)
    W = torch.randn(10, 10, dtype=dtype, generator=g)
    S = torch.randn(7, 10, dtype=dtype, generator=g)
    C = torch.linalg.inv(W.T @ W)
    W_new = batchnorm._rank_k_whitening_update(W, S, 0.3)
    assert_close(
        W_new @ (0.7 * C + 0.3 * sample_covariance(S)) @ W_new.T,
        torch.eye(10, dtype=dtype),
    )


@pytest.mark.parametrize("mean", MEANS)
@pytest.mark.parametrize("mode", ["whitening", "parallel_transport"])
def test_sqrt_whitens_online_covariance(mean, mode, generator, dtype):
    """The "sqrt" matrices whiten the online covariance, computed here directly:
    training (1 - a) T(C) + a C_batch at the batch mean, running T((1 - s) T(C) + s C_batch)
    at the running mean, with the warm-up steps s = max(momentum, 1 / (b + n0))"""
    layer = make_layer(3, mean, mode, "sqrt", momentum=0.05)  # batch rank 4 < dim 6
    a, T = layer.tensor_adaptive_momentum, layer.transport_tensor_fun
    eye = torch.eye(layer.dim, dtype=dtype)
    with torch.no_grad():
        for b in range(20):
            X = random_SPD(3, 5, cond=20, dtype=dtype, generator=generator)
            (mean_b, PM), (_, S), _ = layer._get_norm_parameters(X)
            W = white_matrix(*PM[:2])
            cov_b = sample_covariance(S)
            if b == 0:
                C, G = torch.diagonal(cov_b).mean() * eye, mean_b
            C_b = T(C, G, mean_b)
            assert_close(W @ ((1 - a) * C_b + a * cov_b) @ W.T, eye)
            layer._update_running_parameters((mean_b, PM), (mean_b, S))
            layer.training_step += 1
            s = max(layer.momentum, 1 / (b + 1 + layer.prior_batches.item()))
            G = layer.running_mean
            C = T((1 - s) * C_b + s * cov_b, mean_b, G)
            W = white_matrix(layer.running_rotation, layer.running_whiteTensor)
            assert_close(W @ C @ W.T, eye, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("full_mode", ["ledoit_wolf", "adaptive"])
def test_running_covariance_is_an_average(full_mode, generator, dtype):
    """With the same batch at every step, the running covariance converges to the batch one"""
    layer = make_layer(3, MEANS[0], "parallel_transport", full_mode, momentum=0.5)
    X = random_SPD(3, 40, cond=10, dtype=dtype, generator=generator)
    with torch.no_grad():
        for _ in range(100):
            layer(X)
        target = layer.var_fun(layer.fisher_vec_fun(X, layer.running_mean))
    assert_close(layer.running_covTensor, target)


@pytest.mark.parametrize("mean", MEANS)
def test_same_running_covariance(mean, generator, dtype):
    """With the common warm-up, "adaptive" and "sqrt" have the same running statistics on the same batches"""
    ada = make_layer(3, mean, "parallel_transport", "adaptive", momentum=0.05)
    sqrt = make_layer(3, mean, "parallel_transport", "sqrt", momentum=0.05)
    eye = torch.eye(ada.dim, dtype=dtype)
    with torch.no_grad():
        for _ in range(20):
            X = random_SPD(3, 5, cond=20, dtype=dtype, generator=generator)
            ada(X)
            sqrt(X)
    assert_close(ada.running_mean, sqrt.running_mean)
    W = white_matrix(sqrt.running_rotation, sqrt.running_whiteTensor)
    assert_close(W @ ada.running_covTensor @ W.T, eye, rtol=1e-8, atol=1e-8)


def test_inference_cache(generator, dtype):
    """The cached inverse square root follows the running covariance, also after load_state_dict"""
    layer = make_layer(3, MEANS[0], "parallel_transport", "adaptive")
    X = random_SPD(3, 10, cond=10, dtype=dtype, generator=generator)
    layer(X)
    layer.eval()
    first = layer(X)
    assert_close(layer(X), first)
    other = make_layer(3, MEANS[0], "parallel_transport", "adaptive")
    other(random_SPD(3, 10, cond=10, dtype=dtype, generator=generator))
    layer.load_state_dict(other.state_dict())
    other.eval()
    assert_close(layer(X), other(X))
    assert not torch.allclose(layer(X), first)


@pytest.mark.parametrize("mean", MEANS)
def test_adaptive_running_matches_sqrt(mean, generator, dtype):
    """ "adaptive_running" and "sqrt" have the same training estimate: the matrix of "sqrt" whitens it"""
    run = make_layer(3, mean, "parallel_transport", "adaptive_running", momentum=0.05)
    sqrt = make_layer(3, mean, "parallel_transport", "sqrt", momentum=0.05)
    eye = torch.eye(run.dim, dtype=dtype)
    with torch.no_grad():
        for _ in range(10):
            X = random_SPD(3, 5, cond=20, dtype=dtype, generator=generator)
            params_run, batch_run, _ = run._get_norm_parameters(X)
            params_sqrt, batch_sqrt, _ = sqrt._get_norm_parameters(X)
            W = white_matrix(*params_sqrt[1][:2])
            assert_close(W @ params_run[1] @ W.T, eye, rtol=1e-8, atol=1e-8)
            for lay, params, batch in (
                (run, params_run, batch_run),
                (sqrt, params_sqrt, batch_sqrt),
            ):
                lay._update_running_parameters(params, batch)
                lay.training_step += 1


def test_reload_keeps_running_statistics(generator, dtype):
    """A new layer loading a trained state continues from it, without a new warm-up"""
    layer = make_layer(3, MEANS[0], "parallel_transport", "adaptive_running")
    for _ in range(5):
        layer(random_SPD(3, 5, cond=20, dtype=dtype, generator=generator))
    other = make_layer(3, MEANS[0], "parallel_transport", "adaptive_running")
    other.load_state_dict(layer.state_dict())
    X = random_SPD(3, 5, cond=20, dtype=dtype, generator=generator)
    layer(X)
    other(X)
    assert_close(other.running_covTensor, layer.running_covTensor)
    assert other.num_batches_tracked == 6


@pytest.mark.parametrize("mean", MEANS)
def test_shrinkage_variance(mean, generator, dtype):
    """The scalar variance of "sqrt" is tr(C) / dim, with C the estimate of "adaptive_running",
    in training and in inference"""
    run = make_layer(3, mean, "parallel_transport", "adaptive_running", momentum=0.05)
    sqrt = make_layer(3, mean, "parallel_transport", "sqrt", momentum=0.05, shrinkage=1.0)
    with torch.no_grad():
        for _ in range(10):
            X = random_SPD(3, 5, cond=20, dtype=dtype, generator=generator)
            params_run, batch_run, _ = run._get_norm_parameters(X)
            params_sqrt, batch_sqrt, _ = sqrt._get_norm_parameters(X)
            assert_close(params_sqrt[1][2], torch.trace(params_run[1]) / run.dim)
            for lay, params, batch in (
                (run, params_run, batch_run),
                (sqrt, params_sqrt, batch_sqrt),
            ):
                lay._update_running_parameters(params, batch)
                lay.training_step += 1
    assert_close(sqrt.running_var, torch.trace(run.running_covTensor) / run.dim)


@pytest.mark.parametrize("shrinkage", [0.0, 0.3, 1.0])
@pytest.mark.parametrize("full_mode", ["adaptive_running", "ledoit_wolf"])
def test_shrinkage_is_symmetric(shrinkage, full_mode, generator, dtype):
    """The normalization matrix is (1 - theta) C^(-1/2) + theta (tr(C) / dim)^(-1/2) I,
    in training and in inference"""
    layer = make_layer(3, MEANS[0], "parallel_transport", full_mode, shrinkage=shrinkage)
    X = random_SPD(3, 8, cond=20, dtype=dtype, generator=generator)
    eye = torch.eye(layer.dim, dtype=dtype)

    def expected(data, C):
        w, V = torch.linalg.eigh(C)
        N = (1 - shrinkage) * (V / torch.sqrt(w)) @ V.T + shrinkage * eye / torch.sqrt(
            torch.trace(C) / layer.dim
        )
        return data @ N.T

    with torch.no_grad():
        params, batch, data = layer._get_norm_parameters(X)
        assert_close(layer._tensor_norm_full(data, params[1]), expected(data, params[1]))
        layer._update_running_parameters(params, batch)
        C = layer.running_covTensor
        assert_close(layer._tensor_norm_full(data, C), expected(data, C))


def test_sqrt_shrinkage_one_is_the_scalar_normalization(generator, dtype):
    layer = make_layer(3, MEANS[0], "parallel_transport", "sqrt", shrinkage=1.0)
    X = random_SPD(3, 8, cond=20, dtype=dtype, generator=generator)
    with torch.no_grad():
        params, _, data = layer._get_norm_parameters(X)
        assert_close(layer._tensor_norm_white(data, params[1]), data / torch.sqrt(params[1][2]))


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(full_mode="sqrt", shrinkage=0.5),
        dict(full_mode="adaptive_running", shrinkage=1.5),
        dict(full_mode="adaptive_running", mode_format="diagonal", shrinkage=0.5),
    ],
)
def test_shrinkage_rejected(kwargs):
    with pytest.raises(AssertionError):
        batchnorm.BatchNormSPDMeanMultivariateVariance(
            n_features=3,
            tensor_format=kwargs.get("mode_format", "full"),
            tensor_full_mode=kwargs["full_mode"],
            tensor_shrinkage=kwargs["shrinkage"],
            dtype=torch.float64,
        )


def test_adaptive_momentum_rejected():
    with pytest.raises(AssertionError):
        batchnorm.BatchNormSPDMeanMultivariateVariance(
            n_features=3,
            tensor_format="full",
            tensor_full_mode="sqrt",
            tensor_adaptive_momentum=1.0,
        )
