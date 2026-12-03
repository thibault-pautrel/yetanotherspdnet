import pytest
import torch
from torch.testing import assert_close

import yetanotherspdnet.functions.spd_geometries.kullback_leibler_symmetrized as kullback_leibler_symmetrized
from utils import is_spd, is_symmetric
from yetanotherspdnet.functions.spd_geometries.affine_invariant import (
    affine_invariant_mean_2points,
)
from yetanotherspdnet.functions.spd_linalg import sqrtm_SPD, sym_matrix_to_coordinates
from yetanotherspdnet.random.spd import random_DPD, random_SPD
from yetanotherspdnet.random.stiefel import random_stiefel


@pytest.fixture(scope="module")
def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(scope="module")
def dtype():
    return torch.float64


@pytest.fixture(scope="function")
def generator(device):
    generator = torch.Generator(device=device)
    generator.manual_seed(777)
    return generator


class TestGeometricEuclideanHarmonicCurve:
    """
    Test suite for the geometric mean of euclidean geodescic and harmonic curve
    """

    @pytest.mark.parametrize("n_matrices1, n_matrices2", [(1, 1), (1, 30), (30, 30)])
    @pytest.mark.parametrize("n_features, cond", [(100, 1000)])
    def test_shape(
        self, n_matrices1, n_matrices2, n_features, cond, device, dtype, generator
    ):
        """
        Test that geometric_euclidean_harmonic_curve function works and return appropriate shape
        """
        # generate random SPD points
        point1 = random_SPD(
            n_features,
            n_matrices=n_matrices1,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        point2 = random_SPD(
            n_features,
            n_matrices=n_matrices2,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        # generate random t
        t = torch.rand(1, device=device, dtype=dtype, generator=generator)

        point_auto = kullback_leibler_symmetrized.geometric_euclidean_harmonic_curve(
            point1, point2, t
        )
        point_manual = kullback_leibler_symmetrized.GeometricEuclideanHarmonicCurve(
            point1, point2, t
        )

        assert point_auto.shape == point2.shape
        assert point_auto.device == point2.device
        assert point_auto.dtype == point2.dtype
        assert is_spd(point_auto)

        assert point_manual.shape == point2.shape
        assert point_manual.device == point2.device
        assert point_manual.dtype == point2.dtype
        assert is_spd(point_manual)

        assert_close(point_auto, point_manual)

    @pytest.mark.parametrize("n_matrices", [1, 30])
    @pytest.mark.parametrize("n_features, cond", [(100, 1000)])
    def test_extremities(self, n_matrices, n_features, cond, device, dtype, generator):
        """
        Test that for t=0 and t=1 we get point1 and point2
        """
        # generate random SPD points
        point1 = random_SPD(
            n_features,
            n_matrices=n_matrices,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        point2 = random_SPD(
            n_features,
            n_matrices=n_matrices,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )

        point1_auto = kullback_leibler_symmetrized.geometric_euclidean_harmonic_curve(
            point1, point2, 0
        )
        point2_auto = kullback_leibler_symmetrized.geometric_euclidean_harmonic_curve(
            point1, point2, 1
        )
        point1_manual = kullback_leibler_symmetrized.GeometricEuclideanHarmonicCurve(
            point1, point2, 0
        )
        point2_manual = kullback_leibler_symmetrized.GeometricEuclideanHarmonicCurve(
            point1, point2, 1
        )

        assert_close(point1_auto, point1)
        assert_close(point2_auto, point2)
        assert_close(point1_manual, point1)
        assert_close(point2_manual, point2)

    @pytest.mark.parametrize("n_matrices", [1, 30])
    @pytest.mark.parametrize("n_features, cond", [(100, 1000)])
    def test_symmetry(self, n_matrices, n_features, cond, device, dtype, generator):
        """
        Test the symmetry property of the geodesic
        """
        # generate random SPD points
        point1 = random_SPD(
            n_features,
            n_matrices=n_matrices,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        point2 = random_SPD(
            n_features,
            n_matrices=n_matrices,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        # generate random t
        t = torch.rand(1, device=device, dtype=dtype, generator=generator)

        point_12_auto = kullback_leibler_symmetrized.geometric_euclidean_harmonic_curve(
            point1, point2, t
        )
        point_21_auto = kullback_leibler_symmetrized.geometric_euclidean_harmonic_curve(
            point2, point1, 1 - t
        )
        point_12_manual = kullback_leibler_symmetrized.GeometricEuclideanHarmonicCurve(
            point1, point2, t
        )
        point_21_manual = kullback_leibler_symmetrized.GeometricEuclideanHarmonicCurve(
            point2, point1, 1 - t
        )

        assert_close(point_12_auto, point_21_auto)
        assert_close(point_12_manual, point_21_manual)

    @pytest.mark.parametrize("n_matrices", [1, 30])
    @pytest.mark.parametrize("n_features, cond", [(100, 1000)])
    def test_identical_points(
        self, n_matrices, n_features, cond, device, dtype, generator
    ):
        """
        Test that for t in [0,1], the geodesic between point and point returns point
        """
        # generate 1 SPD matrix
        point = random_SPD(
            n_features,
            n_matrices=n_matrices,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        # generate random t
        t = torch.rand(1, device=device, dtype=dtype, generator=generator)

        point_auto = kullback_leibler_symmetrized.geometric_euclidean_harmonic_curve(
            point, point, t
        )
        point_manual = kullback_leibler_symmetrized.GeometricEuclideanHarmonicCurve(
            point, point, t
        )

        assert_close(point_auto, point)
        assert_close(point_manual, point)

    @pytest.mark.parametrize("n_matrices1, n_matrices2", [(1, 1), (1, 30), (30, 30)])
    @pytest.mark.parametrize("n_features, cond", [(100, 1000)])
    def test_diagonal_matrices(
        self, n_matrices1, n_matrices2, n_features, cond, device, dtype, generator
    ):
        """
        Test that geodesic between 2 diagonal matrices works as expected
        """
        # random diagonal
        point1 = random_DPD(
            n_features,
            n_matrices=n_matrices1,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        diagvals1 = point1.diagonal(dim1=-1, dim2=-2)
        point2 = random_DPD(
            n_features,
            n_matrices=n_matrices2,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        diagvals2 = point2.diagonal(dim1=-1, dim2=-2)
        # random t
        t = torch.rand(1, device=device, dtype=dtype, generator=generator)

        point_auto = kullback_leibler_symmetrized.geometric_euclidean_harmonic_curve(
            point1, point2, t
        )
        point_manual = kullback_leibler_symmetrized.GeometricEuclideanHarmonicCurve(
            point1, point2, t
        )

        expected_diag = torch.sqrt(
            ((1 - t) * diagvals1 + t * diagvals2)
            * 1
            / ((1 - t) * 1 / diagvals1 + t * 1 / diagvals2)
        )
        expected = torch.diag_embed(expected_diag)

        assert_close(point_auto, expected)
        assert_close(point_manual, expected)

    @pytest.mark.parametrize("n_matrices1, n_matrices2", [(1, 1), (1, 30), (30, 30)])
    @pytest.mark.parametrize("n_features, cond", [(100, 1000)])
    def test_commuting_matrices(
        self, n_matrices1, n_matrices2, n_features, cond, device, dtype, generator
    ):
        """
        Test that geodesic between 2 commuting matrices works as expected
        """
        # random diagonal
        diag_point1 = random_DPD(
            n_features,
            n_matrices=n_matrices1,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        diagvals1 = diag_point1.diagonal(dim1=-1, dim2=-2)
        diag_point2 = random_DPD(
            n_features,
            n_matrices=n_matrices2,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        diagvals2 = diag_point2.diagonal(dim1=-1, dim2=-2)
        # random eigvecs
        eigvecs = random_stiefel(
            n_features,
            n_features,
            n_matrices=1,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        # final points
        point1 = eigvecs @ diag_point1 @ eigvecs.transpose(-1, -2)
        point2 = eigvecs @ diag_point2 @ eigvecs.transpose(-1, -2)
        # random t
        t = torch.rand(1, device=device, dtype=dtype, generator=generator)

        point_auto = kullback_leibler_symmetrized.geometric_euclidean_harmonic_curve(
            point1, point2, t
        )
        point_manual = kullback_leibler_symmetrized.GeometricEuclideanHarmonicCurve(
            point1, point2, t
        )

        expected_diag = torch.sqrt(
            ((1 - t) * diagvals1 + t * diagvals2)
            * 1
            / ((1 - t) * 1 / diagvals1 + t * 1 / diagvals2)
        )
        expected = eigvecs @ torch.diag_embed(expected_diag) @ eigvecs.transpose(-1, -2)

        assert_close(point_auto, expected)
        assert_close(point_manual, expected)

    @pytest.mark.parametrize("n_matrices", [1, 30])
    @pytest.mark.parametrize("n_features, cond", [(100, 1000)])
    def test_identity_to_general(
        self, n_matrices, n_features, cond, device, dtype, generator
    ):
        """
        Test that the geodesic between the identity and a random SPD works as expected
        """
        Id = torch.eye(n_features, device=device, dtype=dtype)
        # random point
        point = random_SPD(
            n_features,
            n_matrices=n_matrices,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        # random t
        t = torch.rand(1, device=device, dtype=dtype, generator=generator)

        point_auto = kullback_leibler_symmetrized.geometric_euclidean_harmonic_curve(
            Id, point, t
        )
        point_manual = kullback_leibler_symmetrized.GeometricEuclideanHarmonicCurve(
            Id, point, t
        )

        expected = affine_invariant_mean_2points(
            (1 - t) * Id + t * point,
            torch.linalg.inv((1 - t) * Id + t * torch.linalg.inv(point)),
        )

        assert_close(point_auto, expected)
        assert_close(point_manual, expected)

    @pytest.mark.parametrize("n_matrices1, n_matrices2", [(1, 1), (1, 30), (30, 30)])
    @pytest.mark.parametrize("n_features, cond", [(100, 1000)])
    def test_backward(
        self, n_matrices1, n_matrices2, n_features, cond, device, dtype, generator
    ):
        """
        Test that backward works and that automatic and manual differentiation yield same results
        """
        # generate some random SPD matrices
        X1 = random_SPD(
            n_features,
            n_matrices=n_matrices1,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        X1_manual = X1.clone().detach()
        X1_manual.requires_grad = True
        X1_auto = X1.clone().detach()
        X1_auto.requires_grad = True
        X2 = random_SPD(
            n_features,
            n_matrices=n_matrices2,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        X2_manual = X2.clone().detach()
        X2_manual.requires_grad = True
        X2_auto = X2.clone().detach()
        X2_auto.requires_grad = True
        # random t
        t = torch.rand(1, device=device, dtype=dtype, generator=generator)
        t_manual = t.clone().detach()
        t_manual.requires_grad = True
        t_auto = t.clone().detach()
        t_auto.requires_grad = True

        G_auto = kullback_leibler_symmetrized.geometric_euclidean_harmonic_curve(
            X1_auto, X2_auto, t_auto
        )
        G_manual = kullback_leibler_symmetrized.GeometricEuclideanHarmonicCurve(
            X1_manual, X2_manual, t_manual
        )
        assert_close(G_auto, G_manual)

        loss_manual = torch.norm(G_manual)
        loss_manual.backward()
        loss_auto = torch.norm(G_auto)
        loss_auto.backward()

        assert X1_manual.grad is not None
        assert X1_auto.grad is not None
        assert torch.isfinite(X1_manual.grad).all()
        assert torch.isfinite(X1_auto.grad).all()
        assert is_symmetric(X1_manual.grad)
        assert is_symmetric(X1_auto.grad)
        assert_close(X1_manual.grad, X1_auto.grad)

        assert X2_manual.grad is not None
        assert X2_auto.grad is not None
        assert torch.isfinite(X2_manual.grad).all()
        assert torch.isfinite(X2_auto.grad).all()
        assert is_symmetric(X2_manual.grad)
        assert is_symmetric(X2_auto.grad)
        assert_close(X2_manual.grad, X2_auto.grad)

        assert t_manual.grad is not None
        assert t_auto.grad is not None
        assert torch.isfinite(t_manual.grad).all()
        assert torch.isfinite(t_auto.grad).all()
        assert_close(t_manual.grad, t_auto.grad)


class TestGeometricArithmeticHarmonicMean:
    """
    Test suite for the geometric mean of arithmetic and harmonic means
    """

    @pytest.mark.parametrize("n_matrices", [1, 30])
    @pytest.mark.parametrize("n_features, cond", [(100, 1000)])
    def test_forward_shape(
        self, n_matrices, n_features, cond, device, dtype, generator
    ):
        """
        Test that forward yields correct shape and structure (i.e., SPD solution)
        and that both harmonic_mean and HarmonicMean yield same result
        """
        # generate some SPD matrices
        X = random_SPD(
            n_features,
            n_matrices,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        # compute mean
        G_auto = kullback_leibler_symmetrized.geometric_arithmetic_harmonic_mean(X)
        G_manual = kullback_leibler_symmetrized.GeometricArithmeticHarmonicMean(X)

        assert G_auto.shape == (n_features, n_features)
        assert G_auto.device == X.device
        assert G_auto.dtype == X.dtype
        assert is_spd(G_auto)

        assert G_manual.shape == (n_features, n_features)
        assert G_manual.device == X.device
        assert G_manual.dtype == X.dtype
        assert is_spd(G_manual)

        assert_close(G_auto, G_manual)

    @pytest.mark.parametrize("n_matrices, n_features", [(30, 100)])
    def test_identity_matrices(self, n_matrices, n_features, device, dtype):
        """
        Test that the mean of n_matrices identity matrices is the identity matrix
        """
        Id = torch.eye(n_features, device=device, dtype=dtype)
        data = Id.unsqueeze(0).repeat(n_matrices, 1, 1)

        G_auto = kullback_leibler_symmetrized.geometric_arithmetic_harmonic_mean(data)
        G_manual = kullback_leibler_symmetrized.GeometricArithmeticHarmonicMean(data)

        assert_close(G_auto, Id)
        assert_close(G_manual, Id)

    @pytest.mark.parametrize("n_matrices, n_features, cond", [(30, 100, 1000)])
    def test_diagonal_matrices(
        self, n_matrices, n_features, cond, device, dtype, generator
    ):
        """
        Test that the mean of diagonal matrices is working
        """
        diagmats = random_DPD(
            n_features,
            n_matrices,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        diagvals = diagmats.diagonal(dim1=-1, dim2=-2)

        G_auto = kullback_leibler_symmetrized.geometric_arithmetic_harmonic_mean(
            diagmats
        )
        G_manual = kullback_leibler_symmetrized.GeometricArithmeticHarmonicMean(
            diagmats
        )

        expected_arith = torch.diag_embed(torch.mean(diagvals, dim=0))
        expected_harm = torch.diag_embed(1 / torch.mean(1 / diagvals, dim=0))
        expected = torch.diag_embed(
            torch.sqrt(torch.diag(expected_arith) * torch.diag(expected_harm))
        )

        assert_close(G_auto, expected)
        assert_close(G_manual, expected)

    @pytest.mark.parametrize("n_matrices, n_features, cond", [(30, 100, 1000)])
    def test_commuting_matrices(
        self, n_matrices, n_features, cond, device, dtype, generator
    ):
        """
        Test that the mean of commuting matrices works well
        """
        diagmats = random_DPD(
            n_features,
            n_matrices,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        diagvals = diagmats.diagonal(dim1=-1, dim2=-2)

        eigvecs = random_stiefel(
            n_features,
            n_features,
            n_matrices=1,
            device=device,
            dtype=dtype,
            generator=generator,
        )

        data = eigvecs @ diagmats @ eigvecs.transpose(-2, -1)

        G_auto = kullback_leibler_symmetrized.geometric_arithmetic_harmonic_mean(data)
        G_manual = kullback_leibler_symmetrized.GeometricArithmeticHarmonicMean(data)

        expected_eigvals_arith = torch.diag_embed(torch.mean(diagvals, dim=0))
        expected_eigvals_harm = torch.diag_embed(1 / torch.mean(1 / diagvals, dim=0))
        expected_eigvals = torch.diag_embed(
            torch.sqrt(
                torch.diag(expected_eigvals_arith) * torch.diag(expected_eigvals_harm)
            )
        )
        expected = eigvecs @ expected_eigvals @ eigvecs.transpose(-2, -1)

        assert_close(G_auto, expected)
        assert_close(G_manual, expected)

    @pytest.mark.parametrize("n_matrices", [1, 30])
    @pytest.mark.parametrize("n_features, cond", [(100, 1000)])
    def test_backward(self, n_matrices, n_features, cond, device, dtype, generator):
        """
        Test that backward works and that automatic and manual differentiation yield same results
        """
        # generate some random SPD matrices
        X = random_SPD(
            n_features,
            n_matrices,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )

        X_manual = X.clone().detach()
        X_manual.requires_grad = True
        X_auto = X.clone().detach()
        X_auto.requires_grad = True

        G_auto = kullback_leibler_symmetrized.geometric_arithmetic_harmonic_mean(X_auto)
        G_manual = kullback_leibler_symmetrized.GeometricArithmeticHarmonicMean(
            X_manual
        )

        loss_manual = torch.norm(G_manual)
        loss_manual.backward()
        loss_auto = torch.norm(G_auto)
        loss_auto.backward()

        assert X_manual.grad is not None
        assert X_auto.grad is not None
        assert torch.isfinite(X_manual.grad).all()
        assert torch.isfinite(X_auto.grad).all()
        assert is_symmetric(X_manual.grad)
        assert is_symmetric(X_auto.grad)
        assert_close(X_manual.grad, X_auto.grad)


class TestSymmetrizedKullbackLeiblerStdScalar:
    """
    Test suite for the scalar standard deviation with respect to the symmetrized Kullback-Leibler divergence
    """

    @pytest.mark.parametrize("n_matrices", [1, 30])
    @pytest.mark.parametrize("n_features, cond", [(100, 1000)])
    def test_shape(self, n_matrices, n_features, cond, device, dtype, generator):
        """
        Test that symmetrized_kullback_leibler_std_scalar and SymmetrizedKullbackLeiblerStdScalar
        return correct shape, etc.
        """
        # generate some random SPD matrices
        X = random_SPD(
            n_features,
            n_matrices,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        G = random_SPD(
            n_features,
            n_matrices=1,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )

        std_auto = kullback_leibler_symmetrized.symmetrized_kullback_leibler_std_scalar(
            X, G
        )
        std_manual = (
            kullback_leibler_symmetrized.SymmetrizedKullbackLeiblerStdScalar.apply(X, G)
        )

        assert std_auto.shape == torch.Size([])
        assert std_auto.device == X.device
        assert std_auto.dtype == X.dtype
        assert std_auto >= 0

        assert std_manual.shape == torch.Size([])
        assert std_manual.device == X.device
        assert std_manual.dtype == X.dtype
        assert std_manual >= 0

        assert_close(std_auto, std_manual)

    @pytest.mark.parametrize("n_matrices", [1, 30])
    @pytest.mark.parametrize("n_features, cond", [(100, 1000)])
    def test_zero_std(self, n_matrices, n_features, cond, device, dtype, generator):
        """
        Test that n_matrices same matrices have zero std when reference point is the considered matrix
        """
        G = random_SPD(
            n_features,
            n_matrices=1,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        X = torch.squeeze(G.clone().detach().repeat(n_matrices, 1, 1))

        std_auto = kullback_leibler_symmetrized.symmetrized_kullback_leibler_std_scalar(
            X, G
        )
        std_manual = (
            kullback_leibler_symmetrized.SymmetrizedKullbackLeiblerStdScalar.apply(X, G)
        )

        assert_close(
            std_auto,
            torch.tensor(0.0, device=device, dtype=dtype),
            atol=1e-6,
            rtol=1e-6,
        )
        assert_close(
            std_manual,
            torch.tensor(0.0, device=device, dtype=dtype),
            atol=1e-6,
            rtol=1e-6,
        )

    @pytest.mark.parametrize("n_matrices", [1, 30])
    @pytest.mark.parametrize("n_features, cond", [(100, 1000)])
    def test_diagonal_matrices(
        self, n_matrices, n_features, cond, device, dtype, generator
    ):
        """
        Test that it works as expected for diagonal matrices
        """
        X = random_DPD(
            n_features,
            n_matrices,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        diagvals_X = X.diagonal(dim1=-1, dim2=-2)
        G = random_DPD(
            n_features,
            n_matrices=1,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        diagvals_G = G.diagonal(dim1=-1, dim2=-2)

        std_auto = kullback_leibler_symmetrized.symmetrized_kullback_leibler_std_scalar(
            X, G
        )
        std_manual = (
            kullback_leibler_symmetrized.SymmetrizedKullbackLeiblerStdScalar.apply(X, G)
        )

        expected = torch.sqrt(
            torch.sum((diagvals_X / diagvals_G) + (diagvals_G / diagvals_X))
            / n_matrices
            - 2 * n_features
        )

        assert_close(std_auto, expected)
        assert_close(std_manual, expected)

    @pytest.mark.parametrize("n_matrices", [1, 30])
    @pytest.mark.parametrize("n_features, cond", [(100, 1000)])
    def test_commuting_matrices(
        self, n_matrices, n_features, cond, device, dtype, generator
    ):
        """
        Test that it works as expected for commuting matrices
        """
        diag_X = random_DPD(
            n_features,
            n_matrices,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        diagvals_X = diag_X.diagonal(dim1=-1, dim2=-2)
        diag_G = random_DPD(
            n_features,
            n_matrices=1,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        diagvals_G = diag_G.diagonal(dim1=-1, dim2=-2)

        eigvecs = random_stiefel(
            n_features,
            n_features,
            n_matrices=1,
            device=device,
            dtype=dtype,
            generator=generator,
        )

        X = eigvecs @ diag_X @ eigvecs.transpose(-1, -2)
        G = eigvecs @ diag_G @ eigvecs.transpose(-1, -2)

        std_auto = kullback_leibler_symmetrized.symmetrized_kullback_leibler_std_scalar(
            X, G
        )
        std_manual = (
            kullback_leibler_symmetrized.SymmetrizedKullbackLeiblerStdScalar.apply(X, G)
        )

        expected = torch.sqrt(
            torch.sum((diagvals_X / diagvals_G) + (diagvals_G / diagvals_X))
            / n_matrices
            - 2 * n_features
        )

        assert_close(std_auto, expected)
        assert_close(std_manual, expected)

    @pytest.mark.parametrize("n_matrices", [1, 30])
    @pytest.mark.parametrize("n_features, cond", [(100, 1000)])
    def test_backward(self, n_matrices, n_features, cond, device, dtype, generator):
        """
        Test that manual and automatic gradients are the same
        """
        X = random_SPD(
            n_features,
            n_matrices,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        G = random_SPD(
            n_features,
            n_matrices=1,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        X_manual = X.clone().detach()
        X_manual.requires_grad = True
        X_auto = X.clone().detach()
        X_auto.requires_grad = True

        G_manual = G.clone().detach()
        G_manual.requires_grad = True
        G_auto = G.clone().detach()
        G_auto.requires_grad = True

        std_auto = kullback_leibler_symmetrized.symmetrized_kullback_leibler_std_scalar(
            X_auto, G_auto
        )
        std_manual = (
            kullback_leibler_symmetrized.SymmetrizedKullbackLeiblerStdScalar.apply(
                X_manual, G_manual
            )
        )

        loss_manual = std_manual
        loss_manual.backward()
        loss_auto = std_auto
        loss_auto.backward()

        assert X_manual.grad is not None
        assert X_auto.grad is not None
        assert torch.isfinite(X_manual.grad).all()
        assert torch.isfinite(X_auto.grad).all()
        assert is_symmetric(X_manual.grad)
        assert is_symmetric(X_auto.grad)
        assert_close(X_manual.grad, X_auto.grad)

        assert G_manual.grad is not None
        assert G_auto.grad is not None
        assert torch.isfinite(G_manual.grad).all()
        assert torch.isfinite(G_auto.grad).all()
        assert is_symmetric(G_manual.grad)
        assert is_symmetric(G_auto.grad)
        assert_close(G_manual.grad, G_auto.grad)


class TestSymmetrizedKullbackLeiblerFisherVectorAffineInvariantCoordinates:
    """
    Test suite for Fisher vectors of symmetrized Kullback-Leibler divergence
    """

    @pytest.mark.parametrize("n_matrices", [1, 30])
    @pytest.mark.parametrize("n_features, cond", [(100, 1000)])
    def test_forward_shape(
        self, n_matrices, n_features, cond, device, dtype, generator
    ):
        """
        Test that the output has correct structure
        """
        data = random_SPD(
            n_features,
            n_matrices,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        reference_point = random_SPD(
            n_features,
            n_matrices=1,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )

        vectors_auto = kullback_leibler_symmetrized.symmetrized_kullback_leibler_fisher_vector_affine_invariant_coordinates(
            data, reference_point
        )
        vectors_manual = kullback_leibler_symmetrized.SymmetrizedKullbackLeiblerFisherVectorAffineInvariantCoordinates(
            data, reference_point
        )

        dim = n_features * (n_features + 1) // 2

        if n_matrices > 1:
            assert vectors_auto.shape[:-1] == data.shape[:-2]
        assert vectors_auto.shape[-1] == dim
        assert vectors_auto.device == data.device
        assert vectors_auto.dtype == data.dtype

        if n_matrices > 1:
            assert vectors_manual.shape[:-1] == data.shape[:-2]
        assert vectors_manual.shape[-1] == dim
        assert vectors_manual.device == data.device
        assert vectors_manual.dtype == data.dtype

        assert_close(vectors_auto, vectors_manual)

    @pytest.mark.parametrize("n_features, cond", [(100, 1000)])
    def test_data_at_reference_point(self, n_features, cond, device, dtype, generator):
        """
        Test that vector of reference point at reference point is zero
        """
        reference_point = random_SPD(
            n_features,
            n_matrices=1,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        data = reference_point

        vectors_auto = kullback_leibler_symmetrized.symmetrized_kullback_leibler_fisher_vector_affine_invariant_coordinates(
            data, reference_point
        )
        vectors_manual = kullback_leibler_symmetrized.SymmetrizedKullbackLeiblerFisherVectorAffineInvariantCoordinates(
            data, reference_point
        )

        dim = n_features * (n_features + 1) // 2
        Zeros = torch.zeros(dim, device=device, dtype=dtype)

        assert_close(vectors_auto, Zeros)
        assert_close(vectors_manual, Zeros)

    @pytest.mark.parametrize("n_matrices", [1, 30])
    @pytest.mark.parametrize("n_features, cond", [(100, 1000)])
    def test_sum_at_mean(self, n_matrices, n_features, cond, device, dtype, generator):
        """
        Test that the sum of Fisher vectors at the adequate mean of data is zero
        """
        data = random_SPD(
            n_features,
            n_matrices,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        reference_point = (
            kullback_leibler_symmetrized.geometric_arithmetic_harmonic_mean(data)
        )

        vectors_auto = kullback_leibler_symmetrized.symmetrized_kullback_leibler_fisher_vector_affine_invariant_coordinates(
            data, reference_point
        )
        vectors_manual = kullback_leibler_symmetrized.SymmetrizedKullbackLeiblerFisherVectorAffineInvariantCoordinates(
            data, reference_point
        )

        dim = n_features * (n_features + 1) // 2
        Zeros = torch.zeros(dim, device=device, dtype=dtype)

        if n_matrices == 1:
            assert_close(vectors_auto, Zeros)
            assert_close(vectors_manual, Zeros)
        else:
            assert_close(torch.mean(vectors_auto, dim=0), Zeros)
            assert_close(torch.mean(vectors_manual, dim=0), Zeros)

    @pytest.mark.parametrize("n_features, cond", [(100, 1000)])
    def test_gradient_adequation(self, n_features, cond, device, dtype, generator):
        """
        Test relationship between Fisher vector and (automatic) gradient of corresponding scalar std
        """
        data = random_SPD(
            n_features,
            n_matrices=1,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        reference_point = random_SPD(
            n_features,
            n_matrices=1,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )

        vectors_auto = kullback_leibler_symmetrized.symmetrized_kullback_leibler_fisher_vector_affine_invariant_coordinates(
            data, reference_point
        )
        vectors_manual = kullback_leibler_symmetrized.SymmetrizedKullbackLeiblerFisherVectorAffineInvariantCoordinates(
            data, reference_point
        )

        G = reference_point.detach().clone()
        G.requires_grad = True

        loss = torch.square(
            kullback_leibler_symmetrized.symmetrized_kullback_leibler_std_scalar(
                data, G
            )
        )
        loss.backward()

        G_sqrtm = sqrtm_SPD(G)[0]
        expected = sym_matrix_to_coordinates(-G_sqrtm @ G.grad @ G_sqrtm / 2)

        assert_close(vectors_auto, expected)
        assert_close(vectors_manual, expected)

    @pytest.mark.parametrize("n_matrices", [1])
    @pytest.mark.parametrize("n_features, cond", [(4, 1000)])
    def test_backward(self, n_matrices, n_features, cond, device, dtype, generator):
        """
        Test that manual and automatic gradients are the same
        """
        data = random_SPD(
            n_features,
            n_matrices,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        reference_point = random_SPD(
            n_features,
            n_matrices=1,
            cond=cond,
            device=device,
            dtype=dtype,
            generator=generator,
        )

        X_manual = data.detach().clone()
        X_manual.requires_grad = True
        X_auto = data.detach().clone()
        X_auto.requires_grad = True

        G_manual = reference_point.detach().clone()
        G_manual.requires_grad = True
        G_auto = reference_point.detach().clone()
        G_auto.requires_grad = True

        vectors_auto = kullback_leibler_symmetrized.symmetrized_kullback_leibler_fisher_vector_affine_invariant_coordinates(
            X_auto, G_auto
        )
        vectors_manual = kullback_leibler_symmetrized.SymmetrizedKullbackLeiblerFisherVectorAffineInvariantCoordinates(
            X_manual, G_manual
        )

        loss_manual = torch.norm(vectors_manual)
        loss_manual.backward()
        loss_auto = torch.norm(vectors_auto)
        loss_auto.backward()

        assert X_manual.grad is not None
        assert X_auto.grad is not None
        assert torch.isfinite(X_manual.grad).all()
        assert torch.isfinite(X_auto.grad).all()
        assert is_symmetric(X_manual.grad)
        assert is_symmetric(X_auto.grad)
        assert_close(X_manual.grad, X_auto.grad)

        assert G_manual.grad is not None
        assert G_auto.grad is not None
        assert torch.isfinite(G_manual.grad).all()
        assert torch.isfinite(G_auto.grad).all()
        assert is_symmetric(G_manual.grad)
        assert is_symmetric(G_auto.grad)
        assert_close(G_manual.grad, G_auto.grad)
