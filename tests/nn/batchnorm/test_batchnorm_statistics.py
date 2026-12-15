"""
Re-estimation of the running statistics of the SPD batch norms, realignment of the "sqrt" mode
"""

import pytest
import torch

from yetanotherspdnet.model import SPDnet
from yetanotherspdnet.nn import batchnorm_statistics as statistics
from yetanotherspdnet.nn.batchnorm import (
    BatchNormSPDDomain,
    BatchNormSPDMean,
    BatchNormSPDMeanMultivariateVariance,
    BatchNormSPDMeanScalarVariance,
)


AI, SKL = "affine_invariant", "geometric_arithmetic_harmonic"
N, DIM = 4, 10
FULL = {"tensor_format": "full"}
TENSORS = {
    "diagonal": {"tensor_format": "diagonal", "tensor_bias_init": DIM**-0.5},
    "diagonal_lw": {
        "tensor_format": "diagonal",
        "tensor_bias_init": DIM**-0.5,
        "tensor_diagonal_mode": "ledoit_wolf",
    },
    "scalar": {"tensor_format": "scalar", "tensor_scalar_mode": "trace"},
    "ledoit_wolf": FULL,
    "adaptive": FULL | {"tensor_full_mode": "adaptive"},
    "adaptive_running": FULL | {"tensor_full_mode": "adaptive_running"},
    "sqrt": FULL | {"tensor_full_mode": "sqrt"},
    "sqrt_realigned": FULL | {"tensor_full_mode": "sqrt", "tensor_realign_every": 2},
}


def random_spd(n_samples, seed, n_features=N):
    generator = torch.Generator().manual_seed(seed)
    A = torch.randn(
        n_samples, n_features, 3 * n_features, dtype=torch.float64, generator=generator
    )
    return A @ A.mT / (3 * n_features)


@pytest.mark.parametrize("mode", ["whitening", "parallel_transport"])
@pytest.mark.parametrize("mean_type", [AI, SKL])
@pytest.mark.parametrize("tensor", TENSORS)
def test_reestimate_layer(tensor, mean_type, mode):
    """The normalized data have the mean Covbias and the total variance 1, whatever the statistics before"""
    layer = BatchNormSPDMeanMultivariateVariance(
        N, mean_type, norm_and_bias_mode=mode, **TENSORS[tensor]
    )
    layer(3 * random_spd(16, 0))
    momenta = (layer.momentum, layer.tensor_momentum)
    X = random_spd(1600, 1)
    for policy, atol in (("all", 1e-6), ("batches", 2e-2)):
        statistics.reestimate_layer(layer, list(X.split(50)), policy)
        assert not layer.training and (layer.momentum, layer.tensor_momentum) == momenta
        Y = layer(X)
        torch.testing.assert_close(
            layer.mean_fun(Y), layer.Covbias.detach(), atol=atol, rtol=0.0
        )
        variance = layer.fisher_vec_fun(Y, layer.Covbias).var(0).sum().item()
        assert variance == pytest.approx(1, abs=0.05)
    running_mean = layer.running_mean.clone()
    statistics.reestimate_layer(layer, [2 * X], "tensor")
    torch.testing.assert_close(layer.running_mean, running_mean)


def test_sqrt_whitens_as_adaptive_running():
    """Same normalized vectors up to the orthogonal factor Q, which the re-estimation keeps"""
    outputs, X = [], random_spd(400, 1)
    for tensor in ("adaptive_running", "sqrt"):
        layer = BatchNormSPDMeanMultivariateVariance(N, AI, **TENSORS[tensor])
        for k in range(20):
            layer(random_spd(8, 10 + k))
        if tensor == "sqrt":
            Q = statistics.orthogonal_factor(layer, layer.running_mean)
        statistics.reestimate_layer(layer, [X], "all")
        outputs.append(layer.fisher_vec_fun(layer(X), layer.Covbias))
    torch.testing.assert_close(outputs[1], outputs[0] @ Q.T)
    assert not torch.allclose(Q, torch.eye(DIM, dtype=torch.float64), atol=1e-3)


@pytest.mark.parametrize("tensor", [t for t in TENSORS if t != "sqrt_realigned"])
def test_tensor_momentum_follows_momentum(tensor):
    """Without tensor_momentum, a later change of momentum acts on the tensor too"""
    layer = BatchNormSPDMeanMultivariateVariance(N, AI, **TENSORS[tensor])
    reference = BatchNormSPDMeanMultivariateVariance(
        N, AI, momentum=0.7, **TENSORS[tensor]
    )
    layer.momentum = 0.7
    for k in range(5):
        layer(random_spd(32, k)), reference(random_spd(32, k))
    for (name, value), expected in zip(
        layer.state_dict().items(), reference.state_dict().values()
    ):
        torch.testing.assert_close(value, expected, msg=name)


def test_sqrt_step_one():
    """The whitening matrix of a single batch does not exist with fewer samples than dimensions"""
    layer = BatchNormSPDMeanMultivariateVariance(N, AI, momentum=1.0, **TENSORS["sqrt"])
    with pytest.raises(ValueError, match="reestimate"):
        layer(random_spd(4, 0))


def test_realign():
    """Symmetric whitening matrix every tensor_realign_every batches, same covariance as without realignment"""
    layers = [
        BatchNormSPDMeanMultivariateVariance(N, AI, momentum=0.3, **TENSORS[t])
        for t in ("sqrt", "sqrt_realigned")
    ]
    for k in range(6):
        for layer in layers:
            layer(random_spd(8, k))
        M, S = (layer.running_whiteTensor for layer in layers)
        torch.testing.assert_close(S.T @ S, M.T @ M)
        if k % 2 == 1:
            torch.testing.assert_close(S, S.T)
    assert not torch.allclose(M, M.T)


@pytest.mark.parametrize(
    "batchnorm", [BatchNormSPDMean, BatchNormSPDMeanScalarVariance]
)
def test_other_batchnorms(batchnorm):
    layer, X = batchnorm(N, AI), random_spd(64, 0)
    statistics.reestimate_layer(layer, [X], "all")
    torch.testing.assert_close(layer.running_mean, layer.mean_fun(X))


@pytest.mark.parametrize("tensor", ["scalar", "adaptive_running", "sqrt_realigned"])
def test_reestimate_model_and_new_domain(tensor):
    """Two blocks, one batch norm per domain: only the statistics of the given domains change, then domain 2, absent
    from the training, is accepted in inference"""
    options = dict(TENSORS[tensor])
    model = SPDnet(
        6,
        [5, N],
        3,
        batchnorm=True,
        batchnorm_type="mean_var_multivariate",
        batchnorm_mean_type=AI,
        batchnorm_tensor_format=options.pop("tensor_format"),
        batchnorm_tensor_full_mode=options.pop("tensor_full_mode", "ledoit_wolf"),
        batchnorm_tensor_options=options,
        batchnorm_n_domains=3,
        dtype=torch.float64,
    )
    X, domains = random_spd(60, 0, 6), torch.arange(60) % 2
    model(X, domains).sum().backward()
    new = torch.full((30,), 2)
    model.eval()
    with pytest.raises(AssertionError, match="not seen"):
        model(X[:30], new)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    statistics.reestimate(model, [(X[:30], new), (X[30:], new)])
    changed = {
        k for k, v in model.state_dict().items() if not torch.equal(v, before[k])
    }
    assert changed and all(
        ".batchnorms.2." in k or k.endswith("domains_seen") for k in changed
    )
    assert model(X[:30], new).isfinite().all()
    blocks = [m for m in model.modules() if isinstance(m, BatchNormSPDDomain)]
    assert len(blocks) == 2 and all(block.domains_seen.all() for block in blocks)


def test_common_rotation():
    """A new domain takes the rotation shared by the others"""
    layers = [
        BatchNormSPDMeanMultivariateVariance(N, AI, momentum=0.5, **TENSORS["sqrt"])
        for _ in range(2)
    ]
    for k in range(6):
        for layer in layers:
            layer(random_spd(8, k))
    Q, alignment = statistics.common_rotation(layers)
    assert torch.trace(Q).item() / DIM == pytest.approx(alignment) and alignment < 1
    new = BatchNormSPDMeanMultivariateVariance(N, AI, **TENSORS["sqrt"])
    statistics.start_from(new, Q)
    X = random_spd(100, 9)
    for layer in (new, layers[0]):
        statistics.reestimate_layer(layer, [X], "all")
    torch.testing.assert_close(new(X), layers[0](X))
