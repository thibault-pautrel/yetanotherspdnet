import pytest
import torch
from torch.testing import assert_close
from torch.nn.utils.parametrize import is_parametrized

from yetanotherspdnet.functions.covariance import (
    LedoitWolfCovariance,
    SampleCovariance,
    SampleVariance,
)
from yetanotherspdnet.functions.spd_geometries.affine_invariant_gevd import (
    affine_invariant_mean_gevd,
)
from yetanotherspdnet.functions.spd_geometries.log_euclidean import (
    LogEuclideanLogCoordinates,
    log_euclidean_mean,
    log_euclidean_std_scalar,
)
import yetanotherspdnet.nn.batchnorm as batchnorm
from utils import is_spd, is_symmetric
from yetanotherspdnet.functions.spd_geometries.affine_invariant import (
    AffineInvariantLogCoordinates,
    affine_invariant_mean,
    affine_invariant_std_scalar,
)
from yetanotherspdnet.functions.spd_geometries.kullback_leibler import (
    LeftKullbackLeiblerFisherVectorAffineInvariantCoordinates,
    RightKullbackLeiblerFisherVectorAffineInvariantCoordinates,
    arithmetic_mean,
    harmonic_mean,
    left_kullback_leibler_std_scalar,
    right_kullback_leibler_std_scalar,
)
from yetanotherspdnet.functions.spd_geometries.kullback_leibler_symmetrized import (
    SymmetrizedKullbackLeiblerFisherVectorAffineInvariantCoordinates,
    geometric_arithmetic_harmonic_mean,
    symmetrized_kullback_leibler_std_scalar,
)
from yetanotherspdnet.random.spd import random_SPD


@pytest.fixture(scope="module")
def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(scope="module")
def dtype():
    return torch.float64


@pytest.fixture(scope="module")
def seed():
    return 777


@pytest.fixture(scope="function")
def generator(device, seed):
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return generator


class TestBatchNormSPDMeanMultivariateVariance:
    """
    Test suite for BatchNormSPDMeanMultivariateVariance module
    """

    @pytest.mark.parametrize("n_features", [10])
    @pytest.mark.parametrize(
        "mean_type, mean_options",
        [
            ("affine_invariant", None),
            ("affine_invariant", {"n_iterations": 5}),
            ("affine_invariant_gevd", None),
            ("affine_invariant_gevd", {"n_iterations": 5}),
            ("log_euclidean", None),
            ("arithmetic", None),
            ("harmonic", None),
            (
                "geometric_arithmetic_harmonic",
                None,
            ),
        ],
    )
    @pytest.mark.parametrize("norm_and_bias_mode", ["whitening", "parallel_transport"])
    @pytest.mark.parametrize(
        "tensor_format, tensor_full_mode",
        [("diagonal", "ledoit_wolf"), ("full", "ledoit_wolf"), ("full", "adaptive")],
    )
    def test_initialization(
        self,
        n_features,
        mean_type,
        mean_options,
        norm_and_bias_mode,
        tensor_format,
        tensor_full_mode,
        device,
        dtype,
    ):
        """
        Test that initialization goes as expected
        """
        momentum = 0.1
        dim = n_features * (n_features + 1) // 2
        layer = batchnorm.BatchNormSPDMeanMultivariateVariance(
            n_features,
            mean_type,
            mean_options,
            momentum=momentum,
            norm_and_bias_mode=norm_and_bias_mode,
            tensor_format=tensor_format,
            tensor_full_mode=tensor_full_mode,
            tensor_adaptive_momentum=momentum,
            device=device,
            dtype=dtype,
        )

        assert layer.n_features == n_features
        assert layer.mean_type == mean_type
        assert layer.mean_options == mean_options
        assert layer.momentum == momentum
        # assert layer.norm_only == norm_only
        assert layer.norm_and_bias_mode == norm_and_bias_mode
        assert layer.tensor_adaptive_momentum == momentum
        assert layer.device.type == device.type
        assert layer.dtype == dtype

        assert is_spd(layer.Covbias)
        assert_close(layer.Covbias, torch.eye(n_features, device=device, dtype=dtype))
        if tensor_format == "diagonal":
            assert torch.all(layer.Tensorbias > 0)
            assert_close(
                layer.Tensorbias, torch.ones((dim,), device=device, dtype=dtype)
            )
        elif tensor_format == "full":
            assert is_spd(layer.Tensorbias)
            assert_close(
                layer.Tensorbias,
                torch.eye(dim, device=device, dtype=dtype) / dim**0.5,
            )

        # check that we have two and only two parameters
        assert len(list(layer.parameters())) == 2

        # Covbias
        assert is_parametrized(layer, "Covbias")
        assert isinstance(layer.parametrizations.Covbias.original, torch.nn.Parameter)
        assert layer.Covbias.requires_grad
        # learnable Covbias among the parameters
        assert any("Covbias" in name for name, _ in layer.named_parameters())
        # stdScalarbias
        assert is_parametrized(layer, "Tensorbias")
        assert isinstance(
            layer.parametrizations.Tensorbias.original, torch.nn.Parameter
        )
        assert layer.Tensorbias.requires_grad
        # learnable stdScalarbias among the parameters
        assert any("Tensorbias" in name for name, _ in layer.named_parameters())

    @pytest.mark.parametrize("n_matrices", [30])
    @pytest.mark.parametrize("n_features, cond", [(10, 1000)])
    @pytest.mark.parametrize(
        "mean_type, mean_options",
        [
            ("affine_invariant", None),
            ("affine_invariant", {"n_iterations": 30}),
            ("affine_invariant_gevd", None),
            ("affine_invariant_gevd", {"n_iterations": 30}),
            ("log_euclidean", None),
            ("arithmetic", None),
            ("harmonic", None),
            (
                "geometric_arithmetic_harmonic",
                None,
            ),
        ],
    )
    @pytest.mark.parametrize("norm_and_bias_mode", ["whitening", "parallel_transport"])
    @pytest.mark.parametrize(
        "tensor_format, tensor_full_mode",
        [("diagonal", "ledoit_wolf"), ("full", "ledoit_wolf"), ("full", "adaptive")],
    )
    def test_forward_pass(
        self,
        n_matrices,
        n_features,
        cond,
        mean_type,
        mean_options,
        norm_and_bias_mode,
        tensor_format,
        tensor_full_mode,
        device,
        dtype,
        generator,
    ):
        """
        Test that forward pass returns correct shape, etc.
        and that the output is actually normalized and biased as expected
        """
        momentum = 0.1
        layer = batchnorm.BatchNormSPDMeanMultivariateVariance(
            n_features,
            mean_type,
            mean_options,
            momentum=momentum,
            norm_and_bias_mode=norm_and_bias_mode,
            tensor_format=tensor_format,
            tensor_full_mode=tensor_full_mode,
            tensor_adaptive_momentum=momentum,
            device=device,
            dtype=dtype,
        )
        X = random_SPD(
            n_features,
            n_matrices,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )

        output = layer(X)

        assert output.shape == X.shape
        assert output.dtype == X.dtype
        assert output.device == X.device
        assert is_spd(output)

        # TODO: would be better to perform this test with layer.Covbias not equal to identity
        # and layer.stdScalarbias not equal to one
        if mean_type == "affine_invariant":
            if mean_options is not None:
                # for affine-invariant mean, we can do this check only if good quality estimation, i.e.,
                # a sufficient number of iterations
                G_output = affine_invariant_mean(output, n_iterations=30)
                # Fisher vectors
                data_fisher_output = AffineInvariantLogCoordinates(output, G_output)
            else:
                return
        if mean_type == "affine_invariant_gevd":
            if mean_options is not None:
                # for affine-invariant mean, we can do this check only if good quality estimation, i.e.,
                # a sufficient number of iterations
                G_output = affine_invariant_mean_gevd(output, n_iterations=30)
                # Fisher vectors
                data_fisher_output = AffineInvariantLogCoordinates(output, G_output)
            else:
                return
        elif mean_type == "log_euclidean":
            # This work only when norm_and_bias_mode is "parallel_transport"
            if norm_and_bias_mode == "parallel_transport":
                G_output = log_euclidean_mean(output)
                data_fisher_output = LogEuclideanLogCoordinates(output, G_output)
            else:
                return
        elif mean_type == "arithmetic":
            G_output = arithmetic_mean(output)
            data_fisher_output = (
                LeftKullbackLeiblerFisherVectorAffineInvariantCoordinates(
                    output, G_output
                )
            )
            # Transformation not keeping mean and tensor in that case
            return
        elif mean_type == "harmonic":
            G_output = harmonic_mean(output)
            data_fisher_output = (
                RightKullbackLeiblerFisherVectorAffineInvariantCoordinates(
                    output, G_output
                )
            )
            # Transformation not keeping mean and tensor in that case
            return
        elif mean_type == "geometric_arithmetic_harmonic":
            G_output = geometric_arithmetic_harmonic_mean(output)
            data_fisher_output = (
                SymmetrizedKullbackLeiblerFisherVectorAffineInvariantCoordinates(
                    output, G_output
                )
            )

        # test mean
        assert_close(G_output, layer.Covbias)
        # test tensor
        if tensor_format == "diagonal":
            TensorCov = SampleVariance.apply(data_fisher_output)
            assert_close(TensorCov, layer.Tensorbias)
        elif tensor_format == "full":
            # Transformation not keeping tensor in that case
            return

    @pytest.mark.parametrize("n_features, cond", [(10, 1000)])
    @pytest.mark.parametrize(
        "mean_type, mean_options",
        [
            ("affine_invariant", {"n_iterations": 30}),
            ("affine_invariant_gevd", {"n_iterations": 30}),
            ("log_euclidean", None),
            ("geometric_arithmetic_harmonic", None),
        ],
    )
    @pytest.mark.parametrize("norm_and_bias_mode", ["whitening", "parallel_transport"])
    def test_full_tensor_normalization(
        self,
        n_features,
        cond,
        mean_type,
        mean_options,
        norm_and_bias_mode,
        device,
        dtype,
        generator,
    ):
        """
        Test that normalization with full tensor works as expected
        """
        dim = n_features * (n_features + 1) // 2
        n_matrices = 2 * dim

        momentum = 0.1
        layer = batchnorm.BatchNormSPDMeanMultivariateVariance(
            n_features,
            mean_type,
            mean_options,
            momentum=momentum,
            norm_and_bias_mode=norm_and_bias_mode,
            tensor_format="full",
            tensor_full_mode="adaptive",
            tensor_adaptive_momentum=1,
            device=device,
            dtype=dtype,
        )
        X = random_SPD(
            n_features,
            n_matrices,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )

        output = layer(X)

        if mean_type == "affine_invariant":
            # for affine-invariant mean, we can do this check only if good quality estimation, i.e.,
            # a sufficient number of iterations
            G_output = affine_invariant_mean(output, n_iterations=30)
            # Fisher vectors
            data_fisher_output = AffineInvariantLogCoordinates(output, G_output)
        elif mean_type == "affine_invariant_gevd":
            # for affine-invariant mean, we can do this check only if good quality estimation, i.e.,
            # a sufficient number of iterations
            G_output = affine_invariant_mean_gevd(output, n_iterations=30)
            # Fisher vectors
            data_fisher_output = AffineInvariantLogCoordinates(output, G_output)
        elif mean_type == "log_euclidean":
            # This work only when norm_and_bias_mode is "parallel_transport"
            if norm_and_bias_mode == "parallel_transport":
                G_output = log_euclidean_mean(output)
                data_fisher_output = LogEuclideanLogCoordinates(output, G_output)
            else:
                return
        elif mean_type == "geometric_arithmetic_harmonic":
            # for affine-invariant mean, we can do this check only if good quality estimation, i.e.,
            # a sufficient number of iterations
            G_output = geometric_arithmetic_harmonic_mean(output)
            # Fisher vectors
            data_fisher_output = (
                SymmetrizedKullbackLeiblerFisherVectorAffineInvariantCoordinates(
                    output, G_output
                )
            )

        # test mean
        assert_close(G_output, layer.Covbias)
        # test tensor (Tensorbias is a factor of the output covariance)
        TensorCov = SampleCovariance.apply(data_fisher_output)
        assert_close(TensorCov, layer.Tensorbias @ layer.Tensorbias.T)

    @pytest.mark.parametrize("n_matrices", [30])
    @pytest.mark.parametrize("n_features, cond", [(10, 1000)])
    @pytest.mark.parametrize(
        "mean_type, mean_options",
        [
            ("affine_invariant", None),
            ("affine_invariant", {"n_iterations": 5}),
            ("affine_invariant_gevd", None),
            ("affine_invariant_gevd", {"n_iterations": 5}),
            ("log_euclidean", None),
            ("arithmetic", None),
            ("harmonic", None),
            (
                "geometric_arithmetic_harmonic",
                None,
            ),
        ],
    )
    @pytest.mark.parametrize("norm_and_bias_mode", ["whitening", "parallel_transport"])
    @pytest.mark.parametrize(
        "tensor_format, tensor_full_mode",
        [("diagonal", "ledoit_wolf"), ("full", "ledoit_wolf"), ("full", "adaptive")],
    )
    def test_backward_pass(
        self,
        n_matrices,
        n_features,
        cond,
        mean_type,
        mean_options,
        norm_and_bias_mode,
        tensor_format,
        tensor_full_mode,
        device,
        dtype,
        generator,
    ):
        """
        Test that backward pass works and updates gradients
        """
        layer = batchnorm.BatchNormSPDMeanMultivariateVariance(
            n_features,
            mean_type,
            mean_options,
            momentum=0.1,
            norm_and_bias_mode=norm_and_bias_mode,
            tensor_format=tensor_format,
            tensor_full_mode=tensor_full_mode,
            device=device,
            dtype=dtype,
        )

        X = random_SPD(
            n_features,
            n_matrices,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        X.requires_grad = True

        output = layer(X)
        loss = torch.norm(output)
        loss.backward()

        # check input gradient
        assert X.grad is not None
        assert X.grad.shape == X.shape
        assert not torch.isnan(X.grad).any()
        assert not torch.isinf(X.grad).any()
        assert is_symmetric(X.grad)
        # check Covbias gradient
        original_Covbias = layer.parametrizations.Covbias.original
        assert original_Covbias.grad is not None
        assert not torch.isnan(original_Covbias.grad).any()
        assert not torch.isinf(original_Covbias.grad).any()
        # check stdScalarbias gradient
        original_Tensorbias = layer.parametrizations.Tensorbias.original
        assert original_Tensorbias.grad is not None
        assert not torch.isnan(original_Tensorbias.grad).any()
        assert not torch.isinf(original_Tensorbias.grad).any()

    @pytest.mark.parametrize("n_matrices", [30])
    @pytest.mark.parametrize("n_features, cond", [(10, 1000)])
    @pytest.mark.parametrize(
        "mean_type, mean_options",
        [
            ("affine_invariant", None),
            ("affine_invariant", {"n_iterations": 5}),
            ("affine_invariant_gevd", None),
            ("affine_invariant_gevd", {"n_iterations": 5}),
            ("log_euclidean", None),
            ("arithmetic", None),
            ("harmonic", None),
            (
                "geometric_arithmetic_harmonic",
                None,
            ),
        ],
    )
    @pytest.mark.parametrize("norm_and_bias_mode", ["whitening", "parallel_transport"])
    @pytest.mark.parametrize(
        "tensor_format, tensor_full_mode",
        [("diagonal", "ledoit_wolf"), ("full", "ledoit_wolf"), ("full", "adaptive")],
    )
    def test_parameter_update(
        self,
        n_matrices,
        n_features,
        cond,
        mean_type,
        mean_options,
        norm_and_bias_mode,
        tensor_format,
        tensor_full_mode,
        device,
        dtype,
        generator,
    ):
        """
        Test that parameters can be updated via optimization
        """
        layer = batchnorm.BatchNormSPDMeanMultivariateVariance(
            n_features,
            mean_type,
            mean_options,
            momentum=0.1,
            norm_and_bias_mode=norm_and_bias_mode,
            tensor_format=tensor_format,
            tensor_full_mode=tensor_full_mode,
            device=device,
            dtype=dtype,
        )
        optimizer = torch.optim.SGD(layer.parameters(), lr=0.01)
        X = random_SPD(
            n_features,
            n_matrices,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )

        # store initial Covbias and stdScalarbias
        initial_Covbias = layer.Covbias.clone().detach()
        initial_Tensorbias = layer.Tensorbias.clone().detach()

        # Forward + backward + update
        output = layer(X)
        loss = (output**2).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Check that Covbias and stdScalarbias changed
        assert not torch.allclose(layer.Covbias, initial_Covbias)
        assert not torch.allclose(layer.Tensorbias, initial_Tensorbias)

    # @pytest.mark.parametrize("n_features", [10])
    # @pytest.mark.parametrize(
    #     "mean_type, mean_options",
    #     [
    #         ("affine_invariant", None),
    #         ("affine_invariant", {"n_iterations": 5}),
    #         ("affine_invariant_gevd", None),
    #         ("affine_invariant_gevd", {"n_iterations": 5}),
    #         ("log_euclidean", None),
    #         ("arithmetic", None),
    #         ("harmonic", None),
    #         (
    #             "geometric_arithmetic_harmonic",
    #             None,
    #         ),
    #     ],
    # )
    # @pytest.mark.parametrize("norm_and_bias_mode", ["whitening", "parallel_transport"])
    # @pytest.mark.parametrize(
    #     "tensor_format, tensor_full_mode",
    #     [("diagonal", "ledoit_wolf"), ("full", "ledoit_wolf"), ("full", "adaptive")],
    # )
    # def test_repr_and_str(
    #     self,
    #     n_features,
    #     mean_type,
    #     mean_options,
    #     norm_and_bias_mode,
    #     tensor_format,
    #     tensor_full_mode,
    #     device,
    #     dtype,
    # ):
    #     """
    #     Test string representations
    #     """
    #     layer = batchnorm.BatchNormSPDMeanMultivariateVariance(
    #         n_features,
    #         mean_type,
    #         mean_options,
    #         momentum=0.1,
    #         norm_and_bias_mode=norm_and_bias_mode,
    #         tensor_format=tensor_format,
    #         tensor_full_mode=tensor_full_mode,
    #         device=device,
    #         dtype=dtype,
    #     )
    #
    #     repr_str = repr(layer)
    #     str_str = str(layer)
    #
    #     assert f"n_features={n_features}" in repr_str
    #     assert f"mean_type={mean_type}" in repr_str
    #     assert f"mean_options={mean_options}" in repr_str
    #     assert f"momentum={0.1}" in repr_str
    #     assert f"norm_and_bias_mode={norm_and_bias_mode}" in repr_str
    #     assert f"tensor_format={tensor_format}" in repr_str
    #     assert f"tensor_full_mode={tensor_full_mode}" in repr_str
    #     assert f"device={device}" in repr_str
    #     assert f"dtype={dtype}" in repr_str
    #     assert repr_str == str_str

    @pytest.mark.parametrize("n_features", [10])
    @pytest.mark.parametrize(
        "mean_type, mean_options",
        [
            ("affine_invariant", None),
            ("affine_invariant", {"n_iterations": 5}),
            ("affine_invariant_gevd", None),
            ("affine_invariant_gevd", {"n_iterations": 5}),
            ("log_euclidean", None),
            ("arithmetic", None),
            ("harmonic", None),
            (
                "geometric_arithmetic_harmonic",
                None,
            ),
        ],
    )
    @pytest.mark.parametrize("norm_and_bias_mode", ["whitening", "parallel_transport"])
    @pytest.mark.parametrize(
        "tensor_format, tensor_full_mode",
        [("diagonal", "ledoit_wolf"), ("full", "ledoit_wolf"), ("full", "adaptive")],
    )
    def test_module_mode(
        self,
        n_features,
        mean_type,
        mean_options,
        norm_and_bias_mode,
        tensor_format,
        tensor_full_mode,
        device,
        dtype,
    ):
        """
        Test that module respects train/eval mode
        """
        layer = batchnorm.BatchNormSPDMeanMultivariateVariance(
            n_features,
            mean_type,
            mean_options,
            momentum=0.1,
            norm_and_bias_mode=norm_and_bias_mode,
            tensor_format=tensor_format,
            tensor_full_mode=tensor_full_mode,
            device=device,
            dtype=dtype,
        )

        # Should work in both modes
        layer.train()
        assert layer.training is True

        layer.eval()
        assert layer.training is False
