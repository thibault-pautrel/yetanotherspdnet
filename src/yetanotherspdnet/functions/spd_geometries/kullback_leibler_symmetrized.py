import torch
from torch.autograd import Function

from yetanotherspdnet.functions.spd_linalg import (
    Coloring,
    CongruenceSPD,
    InvmSPD,
    SqrtmAndInvSqrtmSPD,
    SqrtmSPD,
    SymCoordinatesToMatrix,
    SymMatrixToCoordinates,
    coloring,
    congruence_SPD,
    invm_SPD,
    sqrtm_and_inv_sqrtm_SPD,
    sqrtm_SPD,
    sym_coordinates_to_matrix,
    sym_matrix_to_coordinates,
)

from .affine_invariant import (
    AffineInvariantGeodesic,
    AffineInvariantMean2Points,
    affine_invariant_geodesic,
    affine_invariant_mean_2points,
)
from .kullback_leibler import (
    ArithmeticMean,
    EuclideanGeodesic,
    HarmonicCurve,
    HarmonicMean,
    arithmetic_mean,
    euclidean_geodesic,
    harmonic_curve,
    harmonic_mean,
)


def geometric_euclidean_harmonic_curve(
    point1: torch.Tensor, point2: torch.Tensor, t: float | torch.Tensor
) -> torch.Tensor:
    """
    Curve corresponding to the geometric mean of the Euclidean geodesic and the harmonic curve

    Parameters
    ----------
    point1 : torch.Tensor of shape (n_features, n_features) or (..., n_features, n_features)
        SPD matrix (or matrices)

    point2 : torch.Tensor of shape (..., n_features, n_features)
        SPD matrices

    t : float | torch.Tensor
        parameter on the path, should be in [0,1]

    Returns
    -------
    point : torch.Tensor of shape (..., n_features, n_features)
        SPD matrices
    """
    if t == 0.0:
        return point1
    if t == 1.0:
        return point2
    point_euclidean = euclidean_geodesic(point1, point2, t)
    point_harmonic = harmonic_curve(point1, point2, t)
    return affine_invariant_geodesic(point_euclidean, point_harmonic, 0.5)


def GeometricEuclideanHarmonicCurve(
    point1: torch.Tensor, point2: torch.Tensor, t: float | torch.Tensor
) -> torch.Tensor:
    """
    Curve corresponding to the geometric mean of the Euclidean geodesic and the harmonic curve

    Parameters
    ----------
    point1 : torch.Tensor of shape (n_features, n_features) or (..., n_features, n_features)
        SPD matrix (or matrices)

    point2 : torch.Tensor of shape (..., n_features, n_features)
        SPD matrices

    t : float | torch.Tensor
        parameter on the path, should be in [0,1]

    Returns
    -------
    point : torch.Tensor of shape (..., n_features, n_features)
        SPD matrices
    """
    if t == 0.0:
        return point1
    if t == 1.0:
        return point2
    point_euclidean = EuclideanGeodesic.apply(point1, point2, t)
    point_harmonic = HarmonicCurve.apply(point1, point2, t)
    return AffineInvariantGeodesic.apply(point_euclidean, point_harmonic, 0.5)


# -----------------------------------------------
# Geometric mean of arithmetic and harmonic means
# -----------------------------------------------
def geometric_arithmetic_harmonic_mean(
    data: torch.Tensor,
) -> torch.Tensor:
    """
    Geometric mean of the arithmetic and harmonic means of a batch of SPD matrices

    Parameters
    ----------
    data : torch.Tensor of shape (..., n_features, n_features)
        Batch of SPD matrices. The mean is computed along ... axes

    return_arithmetic_harmonic : bool, optional
        Whether to also return arithmetic and harmonic means (for adptative mean update reasons), by default False

    Returns
    -------
    mean : torch.Tensor of shape (n_features, n_features)
        Geometric mean of the arithmetic and harmonic means
    """
    if data.ndim == 2:
        return data
    mean_arithmetic = arithmetic_mean(data)
    mean_harmonic = harmonic_mean(data)
    return affine_invariant_mean_2points(mean_arithmetic, mean_harmonic)


def GeometricArithmeticHarmonicMean(
    data: torch.Tensor,
) -> torch.Tensor:
    """
    Geometric mean of the arithmetic and harmonic means

    Parameters
    ----------
    data : torch.Tensor of shape (..., n_features, n_features)
        Batch of SPD matrices. The mean is computed along ... axes

    Returns
    -------
    mean : torch.Tensor of shape (n_features, n_features)
        Geometric mean of the arithmetic and harmonic means
    """
    if data.ndim == 2:
        return data
    mean_arithmetic = ArithmeticMean.apply(data)
    mean_harmonic = HarmonicMean.apply(data)
    return AffineInvariantMean2Points.apply(mean_arithmetic, mean_harmonic)


# ---------------
# Scalar variance
# ---------------
def symmetrized_kullback_leibler_std_scalar(
    data: torch.Tensor, reference_point: torch.Tensor
) -> torch.Tensor:
    """
    Scalar standard deviation with respect to the symmetrized Kullback-Leibler divergence

    The variance is the mean of 2 SKL(G, X) = tr(G^{-1} X) + tr(X^{-1} G) - 2 n_features,
    with SKL(G, X) = KL(X||G) + KL(G||X). It agrees with the mean squared affine-invariant
    distance to second order, and its gradient gives the Fisher vectors (-grad / 2).

    Parameters
    ----------
    data : torch.Tensor of shape (..., n_features, n_features)
        Batch of SPD matrices

    reference_point : torch.Tensor of shape (n_features, n_features)
        SPD matrix (some kind of mean of data)

    Returns
    -------
    scalar_std : torch.Tensor of shape ()
        scalar standard deviation
    """
    n_matrices = torch.prod(torch.tensor(data.shape[:-2]))
    n_features = data.shape[-1]
    G_inv = torch.cholesky_inverse(torch.linalg.cholesky(reference_point))
    data_inv = torch.cholesky_inverse(torch.linalg.cholesky(data))
    term1 = torch.einsum("ik,...ki->", G_inv, data)
    term2 = torch.einsum("...ik,ki->", data_inv, reference_point)
    # clamp to avoid small numerical errors yielding small negative variance
    return torch.sqrt(
        torch.clamp((term1 + term2) / n_matrices - 2 * n_features, min=0.0)
    )


class SymmetrizedKullbackLeiblerStdScalar(Function):
    """
    Scalar standard deviation with respect to the symmetrized Kullback-Leibler divergence

    The variance is the mean of 2 SKL(G, X) = tr(G^{-1} X) + tr(X^{-1} G) - 2 n_features,
    with SKL(G, X) = KL(X||G) + KL(G||X). It agrees with the mean squared affine-invariant
    distance to second order, and its gradient gives the Fisher vectors (-grad / 2).
    """

    @staticmethod
    def forward(ctx, data: torch.Tensor, reference_point: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the scalar standard deviation with respect to the symmetrized Kullback-Leibler divergence

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        data : torch.Tensor of shape (..., n_features, n_features)
            Batch of SPD matrices

        reference_point : torch.Tensor of shape (n_features, n_features)
            SPD matrix (some kind of mean of data)

        Returns
        -------
        scalar_std : torch.Tensor of shape ()
            scalar standard deviation
        """
        n_matrices = torch.prod(torch.tensor(data.shape[:-2]))
        n_features = data.shape[-1]
        G_inv = torch.cholesky_inverse(torch.linalg.cholesky(reference_point))
        data_inv = torch.cholesky_inverse(torch.linalg.cholesky(data))
        term1 = torch.einsum("ik,...ki->", G_inv, data)
        term2 = torch.einsum("...ik,ki->", data_inv, reference_point)
        # clamp to avoid small numerical errors yielding small negative variance
        std_scalar = torch.sqrt(
            torch.clamp((term1 + term2) / n_matrices - 2 * n_features, min=0.0)
        )
        ctx.n_matrices = n_matrices
        ctx.save_for_backward(data, reference_point, data_inv, G_inv, std_scalar)
        return std_scalar

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Backward pass of the scalar standard deviation with respect to the symmetrized Kullback-Leibler divergence

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        grad_output : torch.Tensor of shape ()
            Gradient of the loss with respect to the output of the scalar standard deviation Function

        Returns
        -------
        grad_input_data : torch.Tensor of shape (..., n_features, n_features)
            gradient of the loss with respect to the input data

        grad_input_reference_point : torch.Tensor of shape (n_features, n_features)
            gradient of the loss with respect to the input reference point
        """
        n_matrices = ctx.n_matrices
        data, reference_point, data_inv, G_inv, std_scalar = ctx.saved_tensors
        grad_input_data = (
            grad_output
            * (G_inv - data_inv @ reference_point @ data_inv)
            / 2
            / std_scalar
            / n_matrices
        )
        grad_input_G = (
            grad_output
            * arithmetic_mean(data_inv - G_inv @ data @ G_inv)
            / 2
            / std_scalar
        )
        return grad_input_data, grad_input_G


def symmetrized_kullback_leibler_fisher_vector_affine_invariant_coordinates(
    data: torch.Tensor, reference_point: torch.Tensor
) -> torch.Tensor:
    """
    Fisher vectors of the symmetrized Kullback-Leibler divergence in coordinates w.r.t. affine-invariant geometry

    The divergence is the sum SKL(G, X) = KL(X||G) + KL(G||X). Its negative gradient at G for the
    affine-invariant metric is (X - G X^{-1} G) / 2, whose coordinates are
    (G^{-1/2} X G^{-1/2} - G^{1/2} X^{-1} G^{1/2}) / 2. They agree with the affine-invariant
    logarithm log(G^{-1/2} X G^{-1/2}) to first order, so that the return map is a retraction.

    Parameters
    ----------
    data : torch.Tensor of shape (..., n_features, n_features)
        Batch of SPD matrices

    reference_point : torch.Tensor of shape (n_features, n_features)
        SPD matrix

    Returns
    -------
    fisher_vectors : torch.Tensor of shape (..., n_features*(n_features+1)//2)
        Batch of coordinates in the tangent space of reference_point
    """
    data_invm = invm_SPD(data)[0]
    G_sqrtm, G_inv_sqrtm, _, _ = sqrtm_and_inv_sqrtm_SPD(reference_point)
    data_transf1 = congruence_SPD(data, G_inv_sqrtm)
    data_transf2 = congruence_SPD(data_invm, G_sqrtm)
    return sym_matrix_to_coordinates(data_transf1 - data_transf2) / 2


def SymmetrizedKullbackLeiblerFisherVectorAffineInvariantCoordinates(
    data: torch.Tensor, reference_point: torch.Tensor
) -> torch.Tensor:
    """
    Fisher vectors of the symmetrized Kullback-Leibler divergence in coordinates w.r.t. affine-invariant geometry

    The divergence is the sum SKL(G, X) = KL(X||G) + KL(G||X). Its negative gradient at G for the
    affine-invariant metric is (X - G X^{-1} G) / 2, whose coordinates are
    (G^{-1/2} X G^{-1/2} - G^{1/2} X^{-1} G^{1/2}) / 2. They agree with the affine-invariant
    logarithm log(G^{-1/2} X G^{-1/2}) to first order, so that the return map is a retraction.

    Parameters
    ----------
    data : torch.Tensor of shape (..., n_features, n_features)
        Batch of SPD matrices

    reference_point : torch.Tensor of shape (n_features, n_features)
        SPD matrix

    Returns
    -------
    fisher_vectors : torch.Tensor of shape (..., n_features*(n_features+1)//2)
        Batch of coordinates in the tangent space of reference_point
    """
    data_invm = InvmSPD.apply(data)
    G_sqrtm, G_inv_sqrtm = SqrtmAndInvSqrtmSPD.apply(reference_point)
    data_transf1 = CongruenceSPD.apply(data, G_inv_sqrtm)
    data_transf2 = CongruenceSPD.apply(data_invm, G_sqrtm)
    return SymMatrixToCoordinates.apply(data_transf1 - data_transf2) / 2


# ------------------------------------------------------------------------------
# Inverse of the Fisher vector map (return map used by the batch normalization)
# ------------------------------------------------------------------------------
# With M = G^{-1/2} X G^{-1/2}, the Fisher vector above is Z = (M - M^{-1}) / 2.
# Solving M^2 - 2 Z M - I = 0 for the SPD root gives M = Z + (I + Z^2)^{1/2} = exp(asinh(Z)),
# so X = G^{1/2} M G^{1/2}. It is the exact inverse of the Fisher vector map, for every
# symmetric Z, and a retraction: M = I + Z + Z^2 / 2 + O(Z^4), as the AI exponential to order 2.
def symmetrized_kullback_leibler_exp_coordinates(
    data_coordinates: torch.Tensor, reference_point: torch.Tensor
) -> torch.Tensor:
    """
    Inverse of the symmetrized Kullback-Leibler Fisher vector map
    (coordinates w.r.t. affine-invariant geometry)

    Parameters
    ----------
    data_coordinates : torch.Tensor of shape (..., n_features*(n_features+1)//2)
        Batch of Fisher vectors in the tangent space of reference_point

    reference_point : torch.Tensor of shape (n_features, n_features)
        SPD matrix

    Returns
    -------
    data : torch.Tensor of shape (..., n_features, n_features)
        Batch of SPD matrices whose Fisher vectors at reference_point are data_coordinates
    """
    Z = sym_coordinates_to_matrix(data_coordinates, reference_point.shape[0])
    ZZ = Z @ Z
    Identity = torch.eye(Z.shape[-1], dtype=Z.dtype, device=Z.device)
    M = Z + sqrtm_SPD(Identity + (ZZ + ZZ.transpose(-2, -1)) / 2)[0]
    return coloring(M, reference_point)


def SymmetrizedKullbackLeiblerExpCoordinates(
    data_coordinates: torch.Tensor, reference_point: torch.Tensor
) -> torch.Tensor:
    """
    Inverse of the symmetrized Kullback-Leibler Fisher vector map
    (coordinates w.r.t. affine-invariant geometry)

    Parameters
    ----------
    data_coordinates : torch.Tensor of shape (..., n_features*(n_features+1)//2)
        Batch of Fisher vectors in the tangent space of reference_point

    reference_point : torch.Tensor of shape (n_features, n_features)
        SPD matrix

    Returns
    -------
    data : torch.Tensor of shape (..., n_features, n_features)
        Batch of SPD matrices whose Fisher vectors at reference_point are data_coordinates
    """
    Z = SymCoordinatesToMatrix.apply(data_coordinates, reference_point.shape[0])
    ZZ = Z @ Z
    Identity = torch.eye(Z.shape[-1], dtype=Z.dtype, device=Z.device)
    M = Z + SqrtmSPD.apply(Identity + (ZZ + ZZ.transpose(-2, -1)) / 2)
    return Coloring.apply(M, reference_point)
