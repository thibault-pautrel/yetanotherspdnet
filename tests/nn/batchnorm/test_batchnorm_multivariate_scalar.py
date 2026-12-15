"""
Tests for the "scalar" tensor format, the formats of the tensor bias and the tensor momentum of
BatchNormSPDMeanMultivariateVariance.
"""

import math

import pytest
import torch
from torch.testing import assert_close

import yetanotherspdnet.nn.batchnorm as batchnorm
from utils import is_spd
from yetanotherspdnet.functions.spd_linalg import sym_kron_coordinates_action
from yetanotherspdnet.random.spd import random_SPD


N, DIM = 4, 10
AI = ("affine_invariant", {"n_iterations": 30})
LE = ("log_euclidean", None)
SKL = ("geometric_arithmetic_harmonic", None)
MEANS = [AI, LE, SKL]


@pytest.fixture(scope="function")
def generator():
    return torch.Generator().manual_seed(777)


def make_layer(mean, **kwargs):
    kwargs = {"norm_and_bias_mode": "parallel_transport", "momentum": 0.1} | kwargs
    return batchnorm.BatchNormSPDMeanMultivariateVariance(N, mean[0], mean[1], **kwargs)


def batch(generator, n_samples=16, cond=100):
    return random_SPD(N, n_samples, cond=cond, dtype=torch.float64, generator=generator)


def set_biases(layer, generator):
    layer.Covbias = batch(generator, 1, cond=5).reshape(N, N)


def skl_loss(G, x):
    """KL(x || G) + KL(G || x)"""
    trace = lambda M: torch.diagonal(M, dim1=-2, dim2=-1).sum(-1)
    return (trace(torch.linalg.solve(G, x)) + trace(torch.linalg.solve(x, G))) / 2 - N


@pytest.mark.parametrize("mean", [AI, LE])
@pytest.mark.parametrize("mode", ["whitening", "parallel_transport"])
def test_scalar_is_full_with_shrinkage_one(mean, mode, generator):
    """AI and LE: the scalar variance is the trace, i.e., the full format with tensor_shrinkage 1"""
    scalar = make_layer(mean, norm_and_bias_mode=mode, tensor_format="scalar")
    full = make_layer(
        mean,
        norm_and_bias_mode=mode,
        tensor_format="full",
        tensor_full_mode="adaptive_running",
        tensor_shrinkage=1.0,
    )
    full.load_state_dict(scalar.state_dict() | {"running_covTensor": torch.eye(DIM)})
    for _ in range(4):
        X = batch(generator)
        assert_close(scalar(X), full(X))
    scalar.eval(), full.eval()
    assert_close(scalar(X), full(X))


@pytest.mark.parametrize("mean", MEANS)
def test_output_statistics(mean, generator):
    """Batch alone and T = I / sqrt(dim): the output has mean Covbias and dispersion 1"""
    layer = make_layer(mean, tensor_format="scalar", tensor_adaptive_momentum=1.0)
    set_biases(layer, generator)
    X = batch(generator, cond=1e4)
    Y = layer(X)
    assert is_spd(Y)
    assert_close(layer.mean_fun(Y), layer.Covbias, atol=1e-8, rtol=1e-8)
    S = layer.fisher_vec_fun(Y, layer.Covbias)
    if mean is SKL:
        dispersion = 2 * skl_loss(layer.Covbias, Y).sum() / (len(X) - 1)
        # the trace normalization is another one
        assert abs((S**2).sum().item() / (len(X) - 1) - 1) > 1e-2
    else:
        dispersion = (S**2).sum() / (len(X) - 1)
    assert_close(dispersion, torch.ones_like(dispersion))


@pytest.mark.parametrize("mode, target", [("unit", 1.0), ("dim", DIM), ("trace", None)])
def test_skl_scalar_mode(mode, target, generator):
    """Dispersion of the normalized Fisher vectors: 1 before the factor sqrt(dim), or dim"""
    layer = make_layer(
        SKL,
        tensor_format="scalar",
        tensor_scalar_mode=mode,
        tensor_adaptive_momentum=1.0,
        tensor_bias_init=DIM**-0.5 if mode == "unit" else 1.0,
    )
    X = batch(generator, n_samples=32)
    Y = layer(X)
    assert_close(layer.mean_fun(Y), layer.Covbias, atol=1e-8, rtol=1e-8)
    if mode == "trace":
        S = layer.fisher_vec_fun(Y, layer.Covbias)
        assert_close((S**2).sum() / 31, torch.tensor(float(DIM), dtype=torch.float64))
    else:
        dispersion = 2 * skl_loss(layer.Covbias, Y).sum() / 31
        assert_close(dispersion, torch.tensor(float(target), dtype=torch.float64))


@pytest.mark.parametrize("size", [1e-6, 1e-2, 1.0, 1e2, 1e8])
def test_skl_scalar_variance(size, generator):
    """Solution of the equation at all scales, equal to the trace for a small dispersion"""
    S = size * torch.randn(12, DIM, dtype=torch.float64, generator=generator)
    S = S - S.mean(0)
    variance = batchnorm._skl_scalar_variance(S, N)
    U = torch.linalg.eigvalsh(
        batchnorm.SymCoordinatesToMatrix.apply(S / torch.sqrt(variance), N)
    )
    assert_close(
        2 / 11 * (U**2 / (1 + torch.sqrt(1 + U**2))).sum(),
        torch.tensor(1.0, dtype=torch.float64),
    )
    assert variance <= (S**2).sum() / 11 * (1 + 1e-12)


@pytest.mark.parametrize("target", [1.0, DIM])
def test_skl_scalar_variance_gradcheck(target, generator):
    S = torch.randn(6, DIM, dtype=torch.float64, generator=generator)
    S = (S - S.mean(0)).requires_grad_()
    assert torch.autograd.gradcheck(
        lambda S: batchnorm._skl_scalar_variance(S, N, target), (S,)
    )


@pytest.mark.parametrize("mean", MEANS)
@pytest.mark.parametrize("tensor_format", ["scalar", "full", "diagonal"])
def test_kronecker_bias(mean, tensor_format, generator):
    """The Kronecker bias is the full bias with the dense matrix of vech(Z) -> vech(A Z A)"""
    options = {"tensor_format": tensor_format, "norm_and_bias_mode": "whitening"}
    kron = make_layer(mean, tensor_bias_format="kronecker", **options)
    full = make_layer(mean, tensor_bias_format="full", **options)
    X = batch(generator)
    if tensor_format != "diagonal":  # same initial bias I / sqrt(dim)
        assert_close(kron(X), full(X))
    kron.Tensorbias = batch(generator, 1, cond=5).reshape(N, N)
    full.Tensorbias = sym_kron_coordinates_action(
        torch.eye(DIM, dtype=torch.float64), kron.Tensorbias
    )
    assert_close(kron(X), full(X))
    assert kron.parametrizations.Tensorbias.original.numel() == DIM


@pytest.mark.parametrize("mean", MEANS)
@pytest.mark.parametrize("tensor_format", ["scalar", "diagonal", "full"])
@pytest.mark.parametrize("bias", ["scalar", "diagonal", "kronecker", "full"])
def test_backward(mean, tensor_format, bias, generator):
    """Gradients of the parameters and of the data against finite differences"""
    layer = make_layer(
        mean,
        tensor_format=tensor_format,
        tensor_bias_format=bias,
        tensor_bias_init=0.5,
        tensor_adaptive_momentum=0.5,
    )
    set_biases(layer, generator)
    X = batch(generator, cond=10)
    layer(X)  # initialization of the running statistics
    state = {k: v.clone() for k, v in layer.state_dict().items()}
    weights = torch.randn(16, N, N, dtype=torch.float64, generator=generator)
    weights = weights + weights.mT

    def loss(X):
        layer.load_state_dict(state | dict(layer.named_parameters()))
        return (layer(X) * weights).sum()

    X.requires_grad_()
    loss(X).backward()
    direction = torch.randn(16, N, N, dtype=torch.float64, generator=generator)
    direction, h = direction + direction.mT, 1e-6
    with torch.no_grad():
        expected = (loss(X + h * direction) - loss(X - h * direction)) / (2 * h)
        assert_close((X.grad * direction).sum(), expected, rtol=1e-4, atol=1e-5)
        for p in layer.parameters():
            direction = torch.randn(p.shape, dtype=torch.float64, generator=generator)
            values = []
            for sign in (1, -1):
                p += sign * h * direction
                values.append(loss(X))
                p -= sign * h * direction
            expected = (values[0] - values[1]) / (2 * h)
            assert_close((p.grad * direction).sum(), expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("tensor_format", ["scalar", "diagonal", "full"])
def test_tensor_momentum(tensor_format, generator):
    """The tensor momentum only changes the running tensor"""
    layers = [
        make_layer(AI, tensor_format=tensor_format, tensor_momentum=m)
        for m in (None, 0.1, 0.001)
    ]
    for _ in range(20):
        X = batch(generator)
        for layer in layers:
            layer(X)
    assert_close(layers[0].running_covTensor, layers[1].running_covTensor)
    assert_close(layers[0].running_mean, layers[2].running_mean)
    assert not torch.allclose(
        layers[0].running_covTensor, layers[2].running_covTensor, rtol=1e-3
    )


def test_default_bias_init():
    full = make_layer(AI, tensor_format="full")
    diagonal = make_layer(AI, tensor_format="diagonal")
    assert_close(full.Tensorbias, torch.eye(DIM, dtype=torch.float64) / math.sqrt(DIM))
    assert_close(diagonal.Tensorbias, torch.ones(DIM, dtype=torch.float64))


@pytest.mark.parametrize("mean_type", ["affine_invariant", SKL])
def test_diagonal_ledoit_wolf(mean_type, generator):
    """The variances are the diagonal of the Ledoit-Wolf covariance, between the ones of the batch and their mean"""
    X = batch(generator, n_samples=16)
    variances = []
    for mode in ("sample", "ledoit_wolf"):
        layer = make_layer(mean_type, tensor_format="diagonal", tensor_diagonal_mode=mode, momentum=1.0)
        layer(X)
        variances.append(layer.running_covTensor)
    sample, shrunk = variances
    assert_close(shrunk.mean(), sample.mean())
    ratio = (shrunk - shrunk.mean()) / (sample - sample.mean())
    assert_close(ratio, ratio[0].expand(DIM), atol=1e-6, rtol=1e-6)
    assert 0 < ratio[0] < 1
