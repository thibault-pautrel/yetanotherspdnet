import copy

import pytest
import torch
from torch.testing import assert_close

import yetanotherspdnet.nn.batchnorm as batchnorm
from utils import is_spd
from yetanotherspdnet.random.spd import random_SPD


@pytest.fixture(scope="module")
def dtype():
    return torch.float64


@pytest.fixture(scope="function")
def generator():
    generator = torch.Generator()
    generator.manual_seed(777)
    return generator


BATCHNORMS = [
    (batchnorm.BatchNormSPDMean, {}),
    (batchnorm.BatchNormSPDMeanScalarVariance, {}),
    (batchnorm.BatchNormSPDMeanMultivariateVariance, {"tensor_format": "diagonal"}),
    (
        batchnorm.BatchNormSPDMeanMultivariateVariance,
        {
            "tensor_format": "full",
            "tensor_full_mode": "adaptive_running",
            "norm_and_bias_mode": "parallel_transport",
        },
    ),
    (
        batchnorm.BatchNormSPDMeanMultivariateVariance,
        {
            "tensor_format": "full",
            "tensor_full_mode": "sqrt",
            "norm_and_bias_mode": "parallel_transport",
        },
    ),
]


def make_layer(batchnorm_class, kwargs, bias_mode, n_domains=3, n_features=3):
    return batchnorm.BatchNormSPDDomain(
        batchnorm_class(n_features, **kwargs), n_domains, bias_mode=bias_mode
    )


def random_batch(generator, dtype, n_domains=3, n_per_domain=4, n_features=3):
    data = random_SPD(
        n_features, n_domains * n_per_domain, cond=20, dtype=dtype, generator=generator
    )
    domains = torch.arange(n_domains).repeat(n_per_domain)
    return data, domains


class TestBatchNormSPDDomain:
    """
    Test suite for BatchNormSPDDomain module
    """

    @pytest.mark.parametrize("bias_mode", ["shared", "domain"])
    @pytest.mark.parametrize("batchnorm_class, kwargs", BATCHNORMS)
    def test_forward_backward(
        self, batchnorm_class, kwargs, bias_mode, generator, dtype
    ):
        """
        Test that outputs are SPD in training and inference, and that gradients flow
        """
        layer = make_layer(batchnorm_class, kwargs, bias_mode)
        data, domains = random_batch(generator, dtype)
        output = layer(data, domains)
        assert output.shape == data.shape
        assert is_spd(output)
        output.sum().backward()
        for parameter in layer.parameters():
            assert parameter.grad is not None
            assert not torch.isnan(parameter.grad).any()
        layer.eval()
        assert is_spd(layer(data, domains))

    @pytest.mark.parametrize("batchnorm_class, kwargs", BATCHNORMS)
    def test_number_of_parameters(self, batchnorm_class, kwargs):
        """
        Test that shared bias parameters are counted once, and domain ones n_domains times
        """
        single = batchnorm_class(n_features=3, **kwargs)
        n_single = sum(parameter.numel() for parameter in single.parameters())
        for bias_mode, n_expected in (("shared", n_single), ("domain", 3 * n_single)):
            layer = make_layer(batchnorm_class, kwargs, bias_mode)
            assert (
                sum(parameter.numel() for parameter in layer.parameters()) == n_expected
            )

    @pytest.mark.parametrize("bias_mode", ["shared", "domain"])
    @pytest.mark.parametrize("batchnorm_class, kwargs", BATCHNORMS)
    def test_same_as_one_layer_per_domain(
        self, batchnorm_class, kwargs, bias_mode, generator, dtype
    ):
        """
        Test that each domain is normalized as by its own layer, on its part of the batch,
        and that the running statistics of the other domains are not changed
        """
        layer = make_layer(batchnorm_class, kwargs, bias_mode)
        references = [copy.deepcopy(bn) for bn in layer.batchnorms]
        for _ in range(3):
            data, domains = random_batch(generator, dtype)
            # domain 2 is absent from this batch
            data, domains = data[domains < 2], domains[domains < 2]
            output = layer(data, domains)
            for domain in (0, 1):
                mask = domains == domain
                assert_close(output[mask], references[domain](data[mask]))
        assert_close(layer.batchnorms[2].running_mean, references[2].running_mean)
        layer.eval()
        for reference in references:
            reference.eval()
        output = layer(data, domains)
        for domain in (0, 1):
            mask = domains == domain
            assert_close(output[mask], references[domain](data[mask]))

    @pytest.mark.parametrize("batchnorm_class, kwargs", BATCHNORMS)
    def test_shared_bias(self, batchnorm_class, kwargs, generator, dtype):
        """
        Test that, with shared bias, an optimizer step changes the bias of all domains alike
        """
        layer = make_layer(batchnorm_class, kwargs, "shared")
        optimizer = torch.optim.SGD(layer.parameters(), lr=0.1)
        data, domains = random_batch(generator, dtype)
        layer(data, domains).sum().backward()
        optimizer.step()
        Covbias = layer.batchnorms[0].Covbias
        assert not torch.allclose(Covbias, torch.eye(3, dtype=dtype))
        for bn in layer.batchnorms[1:]:
            assert_close(bn.Covbias, Covbias)

    def test_invalid_domains(self, generator, dtype):
        """
        Test that domains outside 0, ..., n_domains - 1 or of the wrong shape are refused
        """
        layer = make_layer(batchnorm.BatchNormSPDMean, {}, "shared")
        data, domains = random_batch(generator, dtype)
        for wrong in (domains - 1, domains + 1, domains[:-1], None):
            with pytest.raises(AssertionError):
                layer(data, wrong)

    def test_unseen_domain(self, generator, dtype):
        """
        Test that, in inference, a domain not seen in training is refused
        """
        layer = make_layer(batchnorm.BatchNormSPDMean, {}, "shared")
        data, domains = random_batch(generator, dtype)
        layer(data[domains < 2], domains[domains < 2])
        layer.eval()
        layer(data[domains < 2], domains[domains < 2])
        with pytest.raises(AssertionError):
            layer(data, domains)

    def test_shared_mean_norm_only(self, generator, dtype):
        """
        Test the shared bias mode with a layer without bias (mean_norm_only)
        """
        layer = batchnorm.BatchNormSPDDomain(
            batchnorm.BatchNormSPDMean(3, mean_norm_only=True), 3, bias_mode="shared"
        )
        data, domains = random_batch(generator, dtype)
        assert is_spd(layer(data, domains))

    def test_repr_and_str(self):
        """
        Test string representations
        """
        layer = make_layer(batchnorm.BatchNormSPDMean, {}, "domain")
        assert "BatchNormSPDDomain" in repr(layer)
        assert "n_domains=3" in str(layer)
        assert "bias_mode=domain" in str(layer)
