from collections.abc import Callable

import torch
from torch.autograd import Function

from yetanotherspdnet.functions.scalar_functions import (
    inv,
    inv_derivative,
    inv_scaled_softplus,
    inv_scaled_softplus_derivative,
    inv_sqrt,
    inv_sqrt_derivative,
    scaled_softplus,
    scaled_softplus_derivative,
    sqrt_derivative,
)


def symmetrize(data: torch.Tensor) -> torch.Tensor:
    """
    Symmetrize a tensor along the last two dimensions

    Parameters
    ----------
    data : torch.Tensor of shape (..., n_features, n_features)
        Batch of square matrices

    Returns
    -------
    sym_data : torch.Tensor of shape (..., n_features, n_features)
        Batch of symmetrized matrices
    """
    return torch.real(0.5 * (data + data.transpose(-1, -2)))


def skew_symmetrize(data: torch.Tensor) -> torch.Tensor:
    """
    Skew-symmetrize a tensor along its two last dimensions.

    Parameters
    ----------
    data : torch.Tensor of shape (..., n_features, n_features)
        Batch of square matrices

    Returns
    -------
    skew_data : torch.Tensor of shape (..., n_features, n_features)
        Batch of skew-symmetrized matrices
    """
    return torch.real(0.5 * (data - data.transpose(-1, -2)))


# -----------------------
# Vectorization operators
# -----------------------
def vec_batch(data: torch.Tensor) -> torch.Tensor:
    """
    Vectorize a batch of tensors along last two dimensions

    Parameters
    ----------
    data : torch.Tensor of shape (..., n_rows, n_columns)
        Batch of matrices

    Returns
    -------
    data_vec : torch.Tensor of shape (..., n_rows*n_columns)
        Batch of vectorized matrices
    """
    return data.reshape(*data.shape[:-2], -1)


def unvec_batch(data_vec: torch.Tensor, n_rows: int) -> torch.Tensor:
    """
    Unvectorize a batch of tensors along last dimension

    Parameters
    ----------
    data_vec : torch.Tensor of shape (..., n_rows*n_columns)
        Batch of vectorized matrices

    n_rows : int
        Number of rows of the matrices

    Returns
    -------
    data : torch.Tensor of shape (..., n_rows, n_columns)
        Batch of matrices
    """
    return data_vec.reshape(*data_vec.shape[:-1], n_rows, -1)


class VecBatch(Function):
    """
    Vectorize a batch of matrices along last two dimensions.
    Matrices are assumed to be symmetric (for backward)
    """

    @staticmethod
    def forward(ctx, data: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the vectorization of a batch of matrices

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        data : torch.Tensor of shape (..., n_features, n_features)
            Batch of SPD matrices

        Returns
        -------
        vec_data : torch.Tensor of shape (..., n_features ** 2)
        """
        ctx.n_rows = data.shape[-2]
        return vec_batch(data)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        """
        Backward pass of the vectorization of a batch of symmetric matrices

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        grad_output : torch.Tensor of shape (..., n_features ** 2)
            Gradient of the loss with respect to vectorized input batch of matrices

        Returns
        -------
        grad_input : torch.Tensor of shape (..., n_features, n_features)
            Gradient of the loss with respect to the input batch of matrices
        """
        return symmetrize(unvec_batch(grad_output, ctx.n_rows))


def vech_batch(data: torch.Tensor) -> torch.Tensor:
    """
    Vectorize the lower triangular part of a batch of square matrices

    Parameters
    ----------
    data : torch.Tensor of shape (..., n_features, n_features)
        Batch of matrices

    Returns
    -------
    data_vech : torch.Tensor of shape (..., n_features*(n_features+1)//2)
        Batch of vectorized matrices
    """
    indices = torch.tril_indices(*data.shape[-2:])
    return data[..., indices[0], indices[1]]


def unvech_batch(data_vech: torch.Tensor, n_features: int) -> torch.Tensor:
    """
    Unvectorize a batch of tensors along last dimension,
    assuming that matrices are symmetric

    Parameters
    ----------
    data_vech : torch.Tensor of shape (..., n_features*(n_features+1)//2)
        Batch of vectorized matrices

    n_features : int
        number of features

    Returns
    -------
    data : torch.Tensor of shape (..., n_features, n_features)
        Batch of symmetric matrices
    """
    indices_l = torch.tril_indices(n_features, n_features)
    indices_u = torch.triu_indices(n_features, n_features)
    data = torch.zeros(
        *data_vech.shape[:-1],
        n_features,
        n_features,
        dtype=data_vech.dtype,
        device=data_vech.device,
    )
    # fill lower triangular
    data[..., indices_l[0], indices_l[1]] = data_vech
    # fill upper triangular
    data[..., indices_u[0], indices_u[1]] = data.transpose(-1, -2)[
        ..., indices_u[0], indices_u[1]
    ]
    data = symmetrize(data)
    return data


class VechBatch(Function):
    """
    Half vectorize a batch of symmetric matrices along last two dimensions
    """

    @staticmethod
    def forward(ctx, data: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the half vectorization of a batch of matrices

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        data : torch.Tensor of shape (..., n_features, n_features)
            Batch of SPD matrices

        Returns
        -------
        vech_data : torch.Tensor of shape (..., n_features*(n_features+1) // 2)
        """
        ctx.n_features = data.shape[-1]
        return vech_batch(data)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        """
        Backward pass of the vectorization of a batch of matrices

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        grad_output : torch.Tensor of shape (..., n_features*(n_features+1) // 2)
            Gradient of the loss with respect to half vectorized input batch of symmetric matrices

        Returns
        -------
        grad_input : torch.Tensor of shape (..., n_features, n_features)
            Gradient of the loss with respect to the input batch of symmetric matrices
        """
        return unvech_batch(grad_output, ctx.n_features)


def sym_matrix_to_coordinates(data: torch.Tensor) -> torch.Tensor:
    """
    Extract Euclidean orthonormal coordinates of a batch of symmetric matrices.
    The difference with vech_batch is that off-diagonal elements are scaled by sqrt(2)

    Parameters
    ----------
    data : torch.Tensor of shape (..., n_features, n_features)
        Batch of symmetric matrices

    Returns
    -------
    data_coordinates : torch.Tensor of shape (..., n_features*(n_features+1)//2)
        Euclidean orthonormal coordinates of data
    """
    n_features = data.shape[-1]
    data_sym = symmetrize(data)

    indices = torch.tril_indices(n_features, n_features, device=data.device)

    # Precompute scaling vector
    scale = torch.ones(
        n_features * (n_features + 1) // 2, device=data.device, dtype=data.dtype
    )
    off_diag_mask = indices[0] != indices[1]
    scale[off_diag_mask] = torch.sqrt(
        torch.tensor(2.0, device=data.device, dtype=data.dtype)
    )

    # Extract and scale in one operation
    return data_sym[..., indices[0], indices[1]] * scale


def sym_coordinates_to_matrix(
    data_coordinates: torch.Tensor, n_features: int
) -> torch.Tensor:
    """
    Construct symmetric matrices from a batch of Euclidean orthonormal coordinates.
    The difference with unvech_batch is that off-diagonal elements are scaled by 1/sqrt(2)

    Parameters
    ----------
    data_coordinates : torch.Tensor of shape (..., n_features*(n_features+1)//2)
        Euclidean orthonormal coordinates of data

    n_features : int
        Number of features

    Returns
    -------
    data : torch.Tensor of shape (..., n_features, n_features)
        Batch of symmetric matrices
    """
    indices = torch.tril_indices(n_features, n_features, device=data_coordinates.device)

    # Precompute inverse scaling vector (can cache this)
    inv_scale = torch.ones(
        n_features * (n_features + 1) // 2,
        device=data_coordinates.device,
        dtype=data_coordinates.dtype,
    )
    off_diag_mask = indices[0] != indices[1]
    inv_scale[off_diag_mask] = 1.0 / torch.sqrt(
        torch.tensor(2.0, device=data_coordinates.device, dtype=data_coordinates.dtype)
    )

    # Scale the vectorized data
    data_coordinates_scaled = data_coordinates * inv_scale

    # Create output and fill symmetrically
    data = torch.zeros(
        *data_coordinates.shape[:-1],
        n_features,
        n_features,
        dtype=data_coordinates.dtype,
        device=data_coordinates.device,
    )
    data[..., indices[0], indices[1]] = data_coordinates_scaled
    data[..., indices[1], indices[0]] = data_coordinates_scaled
    data = symmetrize(data)

    return data


class SymMatrixToCoordinates(Function):
    """
    Extract Euclidean orthonormal coordinates of a batch of symmetric matrices.
    The difference with vech_batch is that off-diagonal elements are scaled by sqrt(2)
    """

    @staticmethod
    def forward(ctx, data: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of extracting Euclidean orthonormal coordinates of a batch of symmetric matrices

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        data : torch.Tensor of shape (..., n_features, n_features)
            Batch of symmetric matrices

        Returns
        -------
        data_coordinates : torch.Tensor of shape (..., n_features*(n_features+1)//2)
            Euclidean orthonormal coordinates of data
        """
        ctx.n_features = data.shape[-1]
        return sym_matrix_to_coordinates(data)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        """
        Backward pass of extracting Euclidean orthonormal coordinates of a batch of symmetric matrices

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        grad_output : torch.Tensor of shape (..., n_features*(n_features+1)//2)
            Gradient with respect to Euclidean orthonormal coordinates of data

        Returns
        -------
        grad_input : torch.Tensor of shape (..., n_features, n_features)
            Gradient with respect to data
        """
        return sym_coordinates_to_matrix(grad_output, ctx.n_features)


class SymCoordinatesToMatrix(Function):
    """
    Constructs symmetric matrices from a batch of Euclidean orthonormal coordinates
    """

    @staticmethod
    def forward(ctx, data_coordinates: torch.Tensor, n_features: int) -> torch.Tensor:
        """
        Forward pass of constructing symmetric matrices from Euclidean orthonormal coordinates

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        data_coordinates : torch.Tensor of shape (..., n_features*(n_features+1)//2)
            Euclidean orthonormal coordinates of data

        Returns
        -------
        data : torch.Tensor of shape (..., n_features, n_features)
            Batch of symmetric matrices
        """
        return sym_coordinates_to_matrix(data_coordinates, n_features)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        """
        Backward pass of constructing symmetric matrices from Euclidean orthonormal coordinates

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        grad_output : torch.Tensor of shape (..., n_features, n_features)
            Gradient with respect to batch of symmetric matrices

        Returns
        -------
        grad_input : torch.Tensor of shape (..., n_features*(n_features+1)//2)
            Gradient with respect to Euclidean orthonormal coordinates
        """
        return sym_matrix_to_coordinates(grad_output), None


# -------------------------
# Operations on eigenvalues
# -------------------------
def eigh_operation(
    eigvals: torch.Tensor, eigvecs: torch.Tensor, operation: Callable
) -> torch.Tensor:
    """
    Applies a function on the eigenvalues of a batch of symmetric matrices

    Parameters
    ----------
    eigvals : torch.Tensor of shape (..., n_features)
        Eigenvalues of the corresponding batch of symmetric matrices

    eigvecs : torch.Tensor of shape (..., n_features, n_features)
        Eigenvectors of the corresponding batch of symmetric matrices

    operation : Callable
        Function to apply on eigenvalues

    Returns
    -------
    result : torch.Tensor of shape (..., n_features, n_features)
        Resulting symmetric matrices with operation applied to eigenvalues
    """
    eigvals, eigvecs = (
        torch.real(eigvals),
        torch.real(eigvecs),
    )  # to correct eventual numerical errors...
    _eigvals = operation(eigvals)
    result = (eigvecs * _eigvals.unsqueeze(-2)) @ eigvecs.transpose(-1, -2)
    return result


def _aux_eigh_operation_grad(
    eigvals: torch.Tensor,
    operation: Callable,
    operation_deriv: Callable,
) -> torch.Tensor:
    """
    Constructs matrix to be multiplied (Hadamard product) with transformed output gradient
    to get the input gradient for a function applied on the eigenvalues of a symmetric matrix

    Parameters
    ----------
    eigvals : torch.Tensor of shape (..., n_features)
        eigenvalues of the SPD matrices

    operation : Callable
        Function to apply on eigenvalues

    operation_deriv : Callable
        Derivative of the function to apply on eigenvalues

    Returns
    -------
    aux_mat : torch.Tensor of shape (..., n_features, n_features)
        Matrix to be multiplied (Hadamard product) with transformed output gradient
    """
    eigvals_transformed = operation(eigvals)
    eigvals_deriv = operation_deriv(eigvals)

    denominator = eigvals.unsqueeze(-1) - eigvals.unsqueeze(-2)
    numerator = eigvals_transformed.unsqueeze(-1) - eigvals_transformed.unsqueeze(-2)

    null_denominator = (
        torch.abs(denominator) < 1e-6
    )  # arbitrary value, probably to be changed to be proper... Ammar ?

    numerator = torch.where(null_denominator, eigvals_deriv.unsqueeze(-1), numerator)
    denominator = torch.where(null_denominator, torch.ones_like(numerator), denominator)

    return numerator / denominator


def eigh_operation_grad(
    grad_output: torch.Tensor,
    eigvals: torch.Tensor,
    eigvecs: torch.Tensor,
    operation: Callable,
    operation_deriv: Callable,
) -> torch.Tensor:
    """
    Computes the backpropagation of the gradient for a function applied on
    the eigenvalues of a batch of symmetric matrices

    Parameters
    ----------
    grad_output : torch.Tensor of shape (..., n_features, n_features)
        Gradient of the loss with respect to the output of the operation on eigenvalues

    eigvals : torch.Tensor of shape (..., n_features)
        Eigenvalues of the corresponding batch of symmetric matrices

    eigvecs : torch.Tensor of shape (..., n_features, n_features)
        Eigenvectors of the corresponding batch of symmetric matrices

    operation : Callable
        Function to apply on eigenvalues

    operation_deriv : Callable
        Derivative of the function to apply on eigenvalues

    Returns
    -------
    grad_input : torch.Tensor of shape (..., n_features, n_features)
        Gradient of the loss with respect to the input batch of symmetric matrices
    """
    aux_mat = _aux_eigh_operation_grad(eigvals, operation, operation_deriv)
    middle_term = aux_mat * (
        eigvecs.transpose(-1, -2) @ symmetrize(grad_output) @ eigvecs
    )
    return eigvecs @ middle_term @ eigvecs.transpose(-1, -2)


# ------------------
# Sylvester equation
# ------------------
def solve_sylvester_SPD(
    eigvals: torch.Tensor, eigvecs: torch.Tensor, mat: torch.Tensor
) -> torch.Tensor:
    """
    Solve Sylvester equations in the context of SPD matrices
    relying on eigenvalue decomposition

    Parameters
    ----------
    eigvals : torch.Tensor of shape (..., n_features)
        Eigenvalues of a batch of SPD matrices
    eigvecs : torch.Tensor of shape (..., n_features, n_features)
        Eigenvectors of a batch of SPD matrices
    mat : torch.Tensor of shape (..., n_features, n_features)
        Batch of matrices on the right side of Sylvester equations.
        If matrices are symmetric then the solutions will be symmetric.
        If they are skew-symmetric, then the results will be skew-symmetric.

    Returns
    -------
    result : torch.Tensor of shape (..., n_features, n_features)
        Symmetric matrices solutions to Sylvester equations
    """
    # should those corrections be here though ?
    eigvals, eigvecs = (
        torch.real(eigvals),
        torch.real(eigvecs),
    )  # to correct eventual numerical errors...
    K = 1 / (eigvals.unsqueeze(-1) + eigvals.unsqueeze(-2))
    middle_term = K * (eigvecs.transpose(-1, -2) @ mat @ eigvecs)
    return eigvecs @ middle_term @ eigvecs.transpose(-1, -2)


# ------------------------------------
# Generalized eigenvalue decomposition
# ------------------------------------
def gevd(
    point1: torch.Tensor, point2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Computes the generalized eigenvalue decomposition of an SPD matrix point1 and a symmetric matrix point2

    We have :math: `point1 = general_eigvecs^\top general_eigvecs, point2 = general_eigvecs^\top general_eigvals general_eigvecs`.

    Parameters
    ----------
    point1 : torch.Tensor of shape (n_features, n_features) or (..., n_features, n_features)
        SPD matrix (or batch of same shape as Q)

    point2 : torch.Tensor of shape (..., n_features, n_features)
        Batch of symmetric matrices

    Returns
    -------
    general_eigvals : torch.Tensor of shape (..., n_features)
        Batch of generalized eigenvalues

    general_eigvecs : torch.Tensor of shape (..., n_features, n_features)
        Batch of generalized eigenvectors

    general_eigvecs_inv : torch.Tensor of shape (..., n_features, n_features)
        Inverses of general_eigvecs
    """
    L = torch.linalg.cholesky(point1)
    L_inv = torch.inverse(L)
    general_eigvals, U = torch.linalg.eigh(L_inv @ point2 @ L_inv.transpose(-2, -1))
    return general_eigvals, (L @ U).transpose(-2, -1), L_inv.transpose(-2, -1) @ U


def gevd_operation(
    general_eigvals: torch.Tensor, general_eigvecs: torch.Tensor, operation: Callable
) -> torch.Tensor:
    """
    Applies a function on the generalized eigenvalues of the generalized eigenvalue decomposition
    of a symmetric matrix point2 and a SPD matrix point1.

    We have :math: `point1 = general_eigvecs^\top general_eigvecs, point2 = general_eigvecs^\top general_eigvals general_eigvecs`.

    It returns :math: `general_eigvecs^\top f(general_eigvals) general_eigvecs`.

    Parameters
    ----------
    general_eigvals : torch.Tensor of shape (..., n_features)
        Batch of generalized eigenvalues

    general_eigvecs : torch.Tensor of shape (..., n_features, n_features)
        Batch of generalized eigenvectors

    operation : Callable
        Function to apply on generalized eigenvalues

    Returns
    -------
    result : torch.Tensor of shape (..., n_features, n_features)
        Batch of resulting symmetric matrices with operation applied to generalized eigenvalues
    """
    general_eigvals, general_eigvecs = (
        torch.real(general_eigvals),
        torch.real(general_eigvecs),
    )  # to correct eventual numerical errors...
    _Lambda = operation(general_eigvals)
    result = (
        general_eigvecs.transpose(-1, -2) * _Lambda.unsqueeze(-2)
    ) @ general_eigvecs
    return result


# TODO Issue with dimension of grad_input_1 !!! Need to pass info though -> shape of point1 ?
# Ou alors, on deande a user de sommer quand necessaire ? -> option 2 + logique je pense !
def gevd_operation_grad(
    grad_output: torch.Tensor,
    general_eigvals: torch.Tensor,
    general_eigvecs: torch.Tensor,
    general_eigvecs_inv: torch.Tensor,
    operation: Callable,
    operation_derivative: Callable,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Computes the backpropagation of the gradient for a function applied on the
    generalized eigenvalues of the generalized eigenvalue decomposition of a
    symmetric matrix point2 and a SPD matrix point1.

    We have :math: `point1 = general_eigvecs^\top general_eigvecs, point2 = general_eigvecs^\top general_eigvals general_eigvecs`.

    WARNING: If one point is a single matrix while the other is a batch, this function does not know and
    returns a batch for the gradient of both. The user then needs to sum the result to get the final gradient.
    Torch appears to do it anyway by broadcasting gradient but we believe that this should be done
    manually for good practice.

    Parameters
    ----------
    grad_output : torch.Tensor of shape (..., n_features, n_features)
        Gradient of the loss with respect to the output of the operation on the batch of generalized eigenvalues

    general_eigvals : torch.Tensor of shape (..., n_features)
        Batch of generalized eigenvalues

    general_eigvecs : torch.Tensor of shape (..., n_features, n_features)
        Batch of generalized eigenvectors

    general_eigvecs_inv : torch.Tensor of shape (..., n_features, n_features)
        Inverses of general_eigvecs

    operation : Callable
        Function to apply on generalized eigenvalues

    operation_derivative : Callable
        Derivative of the function to apply on generalized eigenvalues

    Returns
    -------
    grad_point1 : torch.Tensor of shape  (..., n_features, n_features)
        Gradient w.r.t. SPD matrix  point1

    grad_point2 : torch.Tensor of shape (..., n_features, n_features)
        Gradient w.r.t. symmetric matrix point2
    """
    grad_out_cong = (
        general_eigvecs @ symmetrize(grad_output) @ general_eigvecs.transpose(-1, -2)
    )
    aux_mat_point2 = _aux_eigh_operation_grad(
        general_eigvals, operation, operation_derivative
    )
    middle_term_point2 = aux_mat_point2 * grad_out_cong
    grad_point2 = (
        general_eigvecs_inv @ middle_term_point2 @ general_eigvecs_inv.transpose(-1, -2)
    )
    _Lambda = operation(general_eigvals)
    middle_term_point1 = symmetrize(
        grad_out_cong * _Lambda.unsqueeze(-2)
        - middle_term_point2 * general_eigvals.unsqueeze(-2)
    )
    grad_point1 = (
        general_eigvecs_inv @ middle_term_point1 @ general_eigvecs_inv.transpose(-1, -2)
    )
    return grad_point1, grad_point2


# ------------------
# SPD matrix inverse
# ------------------
def invm_SPD(data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Matrix inverse of a batch of SPD matrices

    Parameters
    ----------
    data : torch.Tensor of shape (..., n_features, n_features)
        Batch of SPD matrices

    Returns
    -------
    invm_data : torch.Tensor of shape (..., n_features, n_features)
        Matrix logarithms of the input batch of SPD matrices

    eigvals : torch.Tensor of shape (..., n_features)
        Eigenvalues of matrices in data

    eigvecs : torch.Tensor of shape (..., n_features, n_features)
        Eigenvectors of matrices in data
    """
    eigvals, eigvecs = torch.linalg.eigh(data)
    return eigh_operation(eigvals, eigvecs, inv), eigvals, eigvecs


class InvmSPD(Function):
    """
    Matrix inverse of a batch of SPD matrices
    """

    @staticmethod
    def forward(ctx, data: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the matrix inverse of a batch of SPD matrices

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        data : torch.Tensor of shape (..., n_features, n_features)
            Batch of SPD matrices

        Returns
        -------
        invm_data : torch.Tensor of shape (..., n_features, n_features)
            Matrix logarithms of the input batch of SPD matrices
        """
        invm_data, eigvals, eigvecs = invm_SPD(data)
        ctx.save_for_backward(eigvals, eigvecs)
        return invm_data

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        """
        Backward pass of the matrix inverse of a batch of SPD matrices

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        grad_output : torch.Tensor of shape (..., n_features, n_features)
            Gradient of the loss with respect to matrix inverse of the input batch of SPD matrices

        Returns
        -------
        grad_input : torch.Tensor of shape (..., n_features, n_features)
            Gradient of the loss with respect to the input batch of SPD matrices
        """
        eigvals, eigvecs = ctx.saved_tensors
        return eigh_operation_grad(grad_output, eigvals, eigvecs, inv, inv_derivative)


# ----------------------
# SPD matrix square root
# ----------------------
def sqrtm_SPD(data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Matrix square root of a batch of SPD matrices

    Parameters
    ----------
    data : torch.Tensor of shape (..., n_features, n_features)
        Batch of SPD matrices

    Returns
    -------
    sqrtm_data : torch.Tensor of shape (..., n_features, n_features)
        Matrix logarithms of the input batch of SPD matrices

    eigvals : torch.Tensor of shape (..., n_features)
        Eigenvalues of matrices in data

    eigvecs : torch.Tensor of shape (..., n_features, n_features)
        Eigenvectors of matrices in data
    """
    eigvals, eigvecs = torch.linalg.eigh(data)
    return eigh_operation(eigvals, eigvecs, torch.sqrt), eigvals, eigvecs


class SqrtmSPD(Function):
    """
    Matrix square root of a batch of SPD matrices
    (relies on eigenvalue decomposition)
    """

    @staticmethod
    def forward(ctx, data: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the matrix square root of a batch of SPD matrices

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        data : torch.Tensor of shape (..., n_features, n_features)
            Batch of SPD matrices

        Returns
        -------
        sqrtm_data : torch.Tensor of shape (..., n_features, n_features)
            Matrix square roots of the input batch of SPD matrices
        """
        sqrtm_data, eigvals, eigvecs = sqrtm_SPD(data)
        ctx.save_for_backward(eigvals, eigvecs)
        return sqrtm_data

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        """
        Backward pass of the matrix square root of a batch of SPD matrices

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        grad_output : torch.Tensor of shape (..., n_features, n_features)
            Gradient of the loss with respect to matrix square roots of the input batch of SPD matrices

        Returns
        -------
        grad_input : torch.Tensor of shape (..., n_features, n_features)
            Gradient of the loss with respect to the input batch of SPD matrices
        """
        eigvals, eigvecs = ctx.saved_tensors
        return eigh_operation_grad(
            grad_output, eigvals, eigvecs, torch.sqrt, sqrt_derivative
        )


# ------------------------------
# SPD matrix inverse square root
# ------------------------------
def inv_sqrtm_SPD(
    data: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Matrix inverse square root of a batch of SPD matrices
    (relies on eigenvalue decomposition)

    Parameters
    ----------
    data : torch.Tensor of shape (..., n_features, n_features)
        Batch of SPD matrices

    Returns
    -------
    inv_sqrtm_data : torch.Tensor of shape (..., n_features, n_features)
        Matrix inverse square roots of the input batch of SPD matrices

    eigvals : torch.Tensor of shape (..., n_features)
        Eigenvalues of matrices in data

    eigvecs : torch.Tensor of shape (..., n_features, n_features)
        Eigenvectors of matrices in data
    """
    eigvals, eigvecs = torch.linalg.eigh(data)
    return eigh_operation(eigvals, eigvecs, inv_sqrt), eigvals, eigvecs


class InvSqrtmSPD(Function):
    """
    Matrix inverse square root of a batch of SPD matrices
    (relies on eigenvalue decomposition)
    """

    @staticmethod
    def forward(ctx, data: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the matrix inverse square root of a batch of SPD matrices

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        data : torch.Tensor of shape (..., n_features, n_features)
            Batch of SPD matrices

        Returns
        -------
        inv_sqrtm_data : torch.Tensor of shape (..., n_features, n_features)
            Matrix inverse square roots of the input batch of SPD matrices
        """
        inv_sqrtm_data, eigvals, eigvecs = inv_sqrtm_SPD(data)
        ctx.save_for_backward(eigvals, eigvecs)
        return inv_sqrtm_data

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        """
        Backward pass of the matrix inverse square root of a batch of SPD matrices

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        grad_output : torch.Tensor of shape (..., n_features, n_features)
            Gradient of the loss with respect to matrix square roots of the input batch of SPD matrices

        Returns
        -------
        grad_input : torch.Tensor of shape (..., n_features, n_features)
            Gradient of the loss with respect to the input batch of SPD matrices
        """
        eigvals, eigvecs = ctx.saved_tensors
        return eigh_operation_grad(
            grad_output, eigvals, eigvecs, inv_sqrt, inv_sqrt_derivative
        )


def sqrtm_and_inv_sqrtm_SPD(
    data: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Matrix square root and inverse square root of a batch of SPD matrices
    (relies on eigenvalue decomposition)

    Parameters
    ----------
    data : torch.Tensor of shape (..., n_features, n_features)
        Batch of SPD matrices

    Returns
    -------
    sqrtm_data : torch.Tensor of shape (..., n_features, n_features)
        Matrix square roots of the input batch of SPD matrices

    inv_sqrtm_data : torch.Tensor of shape (..., n_features, n_features)
        Matrix inverse square root of the input batch of SPD matrices

    eigvals : torch.Tensor of shape (..., n_features)
        Eigenvalues of matrices in data

    eigvecs : torch.Tensor of shape (..., n_features, n_features)
        Eigenvectors of matrices in data
    """
    eigvals, eigvecs = torch.linalg.eigh(data)
    return (
        eigh_operation(eigvals, eigvecs, torch.sqrt),
        eigh_operation(eigvals, eigvecs, inv_sqrt),
        eigvals,
        eigvecs,
    )


class SqrtmAndInvSqrtmSPD(Function):
    """
    Matrix square roots and inverse square roots of a batch of SPD matrices
    (relies on eigenvalue decomposition)
    """

    @staticmethod
    def forward(ctx, data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass of the matrix square roots and inverse square roots of a batch of SPD matrices

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        data : torch.Tensor of shape (..., n_features, n_features)
            Batch of SPD matrices

        Returns
        -------
        sqrtm_data : torch.Tensor of shape (..., n_features, n_features)
            Matrix square roots of the input batch of SPD matrices

        inv_sqrtm_data : torch.Tensor of shape (..., n_features, n_features)
            Matrix inverse square root of the input batch of SPD matrices
        """
        data_sqrtm, data_inv_sqrtm, eigvals, eigvecs = sqrtm_and_inv_sqrtm_SPD(data)
        ctx.save_for_backward(eigvals, eigvecs)
        return data_sqrtm, data_inv_sqrtm

    @staticmethod
    def backward(
        ctx, grad_output_sqrtm: torch.Tensor, grad_output_inv_sqrtm: torch.Tensor
    ) -> torch.Tensor:
        """
        Backward pass of the matrix square roots and inverse square roots of a batch of SPD matrices

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        grad_output_sqrtm : torch.Tensor of shape (..., n_features, n_features)
            Gradient of the loss w.r.t. matrix square roots of the input batch of SPD matrices

        grad_output_inv_sqrtm : torch.Tensor of shape (..., n_features, n_features)
            Gradient of the loss w.r.t. matrix inverse square roots of the input batch of SPD matrices

        Returns
        -------
        grad_input_data : torch.Tensor of shape (..., n_features, n_features)
            Gradient of the loss w.r.t. the input batch of SPD matrices
        """
        eigvals, eigvecs = ctx.saved_tensors
        return eigh_operation_grad(
            grad_output_sqrtm, eigvals, eigvecs, torch.sqrt, sqrt_derivative
        ) + eigh_operation_grad(
            grad_output_inv_sqrtm, eigvals, eigvecs, inv_sqrt, inv_sqrt_derivative
        )


# ----------------
# SPD matrix power
# ----------------
def powm_SPD(
    data: torch.Tensor, exponent: float | torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Matrix power of a batch of SPD matrices

    Parameters
    ----------
    data : torch.Tensor of shape (..., n_features, n_features)
        Batch of SPD matrices

    exponent : torch.float
        Power exponent

    Returns
    -------
    powm_data : torch.Tensor of shape (..., n_features, n_features)
        Matrix powers of the input batch of SPD matrices

    eigvals : torch.Tensor of shape (..., n_features)
        Eigenvalues of matrices in data

    eigvecs : torch.Tensor of shape (..., n_features, n_features)
        Eigenvectors of matrices in data
    """
    eigvals, eigvecs = torch.linalg.eigh(data)
    pow_fun = lambda x: torch.pow(x, exponent)
    return eigh_operation(eigvals, eigvecs, pow_fun), eigvals, eigvecs


class PowmSPD(Function):
    """
    Matrix power of a batch of SPD matrices
    (relies on eigenvalue decomposition)
    """

    @staticmethod
    def forward(
        ctx, data: torch.Tensor, exponent: float | torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass of the matrix power of a batch of SPD matrices

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        data : torch.Tensor of shape (..., n_features, n_features)
            Batch of SPD matrices

        exponent : torch.float
            Power exponent

        Returns
        -------
        powm_data : torch.Tensor of shape (..., n_features, n_features)
            Matrix powers of the input batch of SPD matrices
        """
        powm_data, eigvals, eigvecs = powm_SPD(data, exponent)
        ctx.save_for_backward(eigvals, eigvecs, exponent)
        return powm_data

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Backward pass of the matrix power of a batch of SPD matrices

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        grad_output : torch.Tensor of shape (..., n_features, n_features)
            Gradient of the loss with respect to matrix powers of the input batch of SPD matrices

        Returns
        -------
        grad_input_data : torch.Tensor of shape (..., n_features, n_features)
            Gradient of the loss with respect to the input batch of SPD matrices

        grad_input_exponent : torch.float
            Gradient of the loss with respect to the power exponent
        """
        eigvals, eigvecs, exponent = ctx.saved_tensors
        pow_fun = lambda x: torch.pow(x, exponent)
        pow_deriv = lambda x: exponent * torch.pow(x, exponent - 1)
        exponent_deriv_fun = lambda x: torch.pow(x, exponent) * torch.log(x)
        return (
            eigh_operation_grad(grad_output, eigvals, eigvecs, pow_fun, pow_deriv),
            (grad_output @ eigh_operation(eigvals, eigvecs, exponent_deriv_fun))
            .diagonal(offset=0, dim1=-1, dim2=-2)
            .sum()
            .reshape(exponent.shape),
        )


# --------------------
# SPD matrix logarithm
# --------------------
def logm_SPD(data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Matrix logarithm of a batch of SPD matrices

    Parameters
    ----------
    data : torch.Tensor of shape (..., n_features, n_features)
        Batch of SPD matrices

    Returns
    -------
    logm_data : torch.Tensor of shape (..., n_features, n_features)
        Matrix logarithms of the input batch of SPD matrices

    eigvals : torch.Tensor of shape (..., n_features)
        Eigenvalues of matrices in data

    eigvecs : torch.Tensor of shape (..., n_features, n_features)
        Eigenvectors of matrices in data
    """
    eigvals, eigvecs = torch.linalg.eigh(data)
    return eigh_operation(eigvals, eigvecs, torch.log), eigvals, eigvecs


class LogmSPD(Function):
    """
    Matrix logarithm of a batch of SPD matrices
    (relies on eigenvalue decomposition)
    """

    @staticmethod
    def forward(ctx, data: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the matrix logarithm of a batch of SPD matrices

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        data : torch.Tensor of shape (..., n_features, n_features)
            Batch of SPD matrices

        Returns
        -------
        logm_data : torch.Tensor of shape (..., n_features, n_features)
            Matrix logarithms of the input batch of SPD matrices
        """
        logm_data, eigvals, eigvecs = logm_SPD(data)
        ctx.save_for_backward(eigvals, eigvecs)
        return logm_data

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        """
        Backward pass of the matrix logarithm of a batch of SPD matrices

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        grad_output : torch.Tensor of shape (..., n_features, n_features)
            Gradient of the loss with respect to matrix logarithms of the input batch of SPD matrices

        Returns
        -------
        grad_input : torch.Tensor of shape (..., n_features, n_features)
            Gradient of the loss with respect to the input batch of SPD matrices
        """
        eigvals, eigvecs = ctx.saved_tensors
        return eigh_operation_grad(grad_output, eigvals, eigvecs, torch.log, inv)


# ----------------------------
# Symmetric matrix exponential
# ----------------------------
def expm_symmetric(
    data: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Matrix exponential of a batch of symmetric matrices

    Parameters
    ----------
    data : torch.Tensor of shape (..., n_features, n_features)
        Batch of symmetric matrices

    Returns
    -------
    expm_data : torch.Tensor of shape (..., n_features, n_features)
        Matrix exponentials of the input batch of symmetric matrices

    eigvals : torch.Tensor of shape (..., n_features)
        Eigenvalues of matrices in data

    eigvecs : torch.Tensor of shape (..., n_features, n_features)
        Eigenvectors of matrices in data
    """
    eigvals, eigvecs = torch.linalg.eigh(data)
    return eigh_operation(eigvals, eigvecs, torch.exp), eigvals, eigvecs


class ExpmSymmetric(Function):
    """
    Matrix exponential of a batch of symmetric matrices
    (relies on eigenvalue decomposition)
    """

    @staticmethod
    def forward(ctx, data: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the matrix exponential of a batch of symmetric matrices

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        data : torch.Tensor of shape (..., n_features, n_features)
            Batch of symmetric matrices

        Returns
        -------
        expm_data : torch.Tensor of shape (..., n_features, n_features)
            Matrix exponentials of the input batch of symmetric matrices
        """
        expm_data, eigvals, eigvecs = expm_symmetric(data)
        ctx.save_for_backward(eigvals, eigvecs)
        return expm_data

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        """
        Backward pass of the matrix exponential of a batch of symmetric matrices

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        grad_output : torch.Tensor of shape (..., n_features, n_features)
            Gradient of the loss with respect to matrix exponentials of the input batch of symmetric matrices

        Returns
        -------
        grad_input : torch.Tensor of shape (..., n_features, n_features)
            Gradient of the loss with respect to the input batch of symmetric matrices
        """
        eigvals, eigvecs = ctx.saved_tensors
        return eigh_operation_grad(grad_output, eigvals, eigvecs, torch.exp, torch.exp)


# -------------------------
# Scaled SoftPlus Symmetric
# -------------------------
def scaled_softplus_symmetric(
    data: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Scaled matrix SoftPlus of a batch of symmetric matrices.
    It is scaled so that: f(0) = 1, f(x) -> 0 as x -> -inf and
    f'(x) -> 1 as x -> +inf

    Parameters
    ----------
    data : torch.Tensor of shape (..., n_features, n_features)
        Batch of symmetric matrices

    Returns
    -------
    softplus_data : torch.Tensor of shape (..., n_features, n_features)
        Matrix SoftPlus of the input batch of symmetric matrices

    eigvals : torch.Tensor of shape (..., n_features)
        Eigenvalues of matrices in data

    eigvecs : torch.Tensor of shape (..., n_features, n_features)
        Eigenvectors of matrices in data
    """
    eigvals, eigvecs = torch.linalg.eigh(data)
    return eigh_operation(eigvals, eigvecs, scaled_softplus), eigvals, eigvecs


class ScaledSoftPlusSymmetric(Function):
    """
    Scaled matrix SoftPlus of a batch of symmetric matrices.
    It is scaled so that: f(0) = 1, f(x) -> 0 as x -> -inf and
    f'(x) -> 1 as x -> +inf
    """

    @staticmethod
    def forward(ctx, data: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the scaled matrix SoftPlus of a batch of symmetric matrices

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        data : torch.Tensor of shape (..., n_features, n_features)
            Batch of symmetric matrices

        Returns
        -------
        softplus_data : torch.Tensor of shape (..., n_features, n_features)
            Matrix SoftPlus of the input batch of symmetric matrices
        """
        softplus_data, eigvals, eigvecs = scaled_softplus_symmetric(data)
        ctx.save_for_backward(eigvals, eigvecs)
        return softplus_data

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        """
        Backward pass of the scaled matrix SoftPlus of a batch of symmetric matrices

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        grad_output : torch.Tensor of shape (..., n_features, n_features)
            Gradient of the loss with respect to matrix SoftPlus of the input batch of symmetric matrices

        Returns
        -------
        grad_input : torch.Tensor of shape (..., n_features, n_features)
            Gradient of the loss with respect to the input batch of symmetric matrices
        """
        eigvals, eigvecs = ctx.saved_tensors
        return eigh_operation_grad(
            grad_output, eigvals, eigvecs, scaled_softplus, scaled_softplus_derivative
        )


# ---------------------------
# Inverse Scaled SoftPlus SPD
# ---------------------------
def inv_scaled_softplus_SPD(
    data: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Inverse scaled SoftPlus of a batch of SPD matrices

    Parameters
    ----------
    data : torch.Tensor of shape (..., n_features, n_features)
        Batch of SPD matrices

    Returns
    -------
    inv_softplus_data : torch.Tensor of shape (..., n_features, n_features)
        Matrix logarithms of the input batch of SPD matrices

    eigvals : torch.Tensor of shape (..., n_features)
        Eigenvalues of matrices in data

    eigvecs : torch.Tensor of shape (..., n_features, n_features)
        Eigenvectors of matrices in data
    """
    eigvals, eigvecs = torch.linalg.eigh(data)
    return eigh_operation(eigvals, eigvecs, inv_scaled_softplus), eigvals, eigvecs


class InvScaledSoftPlusSPD(Function):
    """
    Matrix inverse scaled SoftPlus of a batch of SPD matrices
    """

    @staticmethod
    def forward(ctx, data: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the matrix inverse scaled SoftPlus of a batch of SPD matrices

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        data : torch.Tensor of shape (..., n_features, n_features)
            Batch of SPD matrices

        Returns
        -------
        inv_softplus_data : torch.Tensor of shape (..., n_features, n_features)
            Matrix logarithms of the input batch of SPD matrices
        """
        inv_softplus_data, eigvals, eigvecs = inv_scaled_softplus_SPD(data)
        ctx.save_for_backward(eigvals, eigvecs)
        return inv_softplus_data

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        """
        Backward pass of the matrix inverse scaled SoftPlus of a batch of SPD matrices

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        grad_output : torch.Tensor of shape (..., n_features, n_features)
            Gradient of the loss with respect to matrix inverse SoftPlus of the input batch of SPD matrices

        Returns
        -------
        grad_input : torch.Tensor of shape (..., n_features, n_features)
            Gradient of the loss with respect to the input batch of SPD matrices
        """
        eigvals, eigvecs = ctx.saved_tensors
        return eigh_operation_grad(
            grad_output,
            eigvals,
            eigvecs,
            inv_scaled_softplus,
            inv_scaled_softplus_derivative,
        )


# -----------------------------------------------------
# ReLu activation function on eigenvalues of SPD matrix
# -----------------------------------------------------
def eigh_relu(
    data: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    ReLu activation function on the eigenvalues of SPD matrices

    Parameters
    ----------
    data : torch.Tensor of shape (..., n_features, n_features)
        Batch of SPD matrices

    eps : float
        Value for the rectification of the eigenvalues

    Returns
    -------
    data_transformed : torch.Tensor of shape (..., n_features, n_features)
        Batch of SPD matrices with rectified eigenvalues

    eigvals : torch.Tensor of shape (..., n_features)
        Eigenvalues of matrices in data

    eigvecs : torch.Tensor of shape (..., n_features, n_features)
        Eigenvectors of matrices in data
    """
    eigvals, eigvecs = torch.linalg.eigh(data)
    operation = lambda x: torch.clamp(x, min=eps)
    return eigh_operation(eigvals, eigvecs, operation), eigvals, eigvecs


class EighReLu(Function):
    """
    ReLu activation function on the eigenvalues of SPD matrices
    """

    @staticmethod
    def forward(ctx, data: torch.Tensor, eps: float) -> torch.Tensor:
        """
        Forward pass of the ReLu activation function on the eigenvalues of SPD matrices

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to save tensors for the backward pass

        data : torch.Tensor of shape (..., n_features, n_features)
            Batch of SPD matrices

        eps : float
            Value for the rectification of the eigenvalues

        Returns
        -------
        data_transformed : torch.Tensor of shape (..., n_features, n_features)
            Batch of SPD matrices with rectified eigenvalues
        """
        data_transformed, eigvals, eigvecs = eigh_relu(data, eps)
        ctx.save_for_backward(eigvals, eigvecs)
        ctx.eps = eps
        return data_transformed

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        """
        Backward pass of the ReLu activation function on the eigenvalues of SPD matrices

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to save tensors for the backward pass

        grad_output : torch.Tensor of shape (..., n_features, n_features)
            Gradient of the loss with respect to the output batch of SPD matrices

        Returns
        -------
        grad_input : torch.Tensor of shape (..., n_features, n_features)
            Gradient of the loss with respect to the input batch of SPD matrices
        """
        eps = ctx.eps
        eigvals, eigvecs = ctx.saved_tensors
        operation = lambda x: torch.clamp(x, min=eps)
        operation_deriv = lambda x: (x > eps).type(x.dtype)
        return (
            eigh_operation_grad(
                grad_output, eigvals, eigvecs, operation, operation_deriv
            ),
            None,
        )


# -----------------------------------
# Various congruences of SPD matrices
# -----------------------------------
def congruence_SPD(data: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """
    Congruence of a batch of SPD matrices with an SPD matrix

    Parameters
    ----------
    data : torch.Tensor of shape (..., n_features, n_features)
        Batch of SPD matrices

    matrix : torch.Tensor of shape (n_features, n_features)
        SPD matrix

    Returns
    -------
    data_transformed : torch.Tensor of shape (..., n_features, n_features)
        Transformed batch of SPD matrices
    """
    return matrix @ data @ matrix


class CongruenceSPD(Function):
    """
    Congruence of a batch of SPD matrices with an SPD matrix
    """

    @staticmethod
    def forward(ctx, data: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the congruence of a batch of SPD matrices with an SPD matrix

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        data : torch.Tensor of shape (..., n_features, n_features)
            Batch of SPD matrices

        matrix : torch.Tensor of shape (n_features, n_features)
            SPD matrix

        Returns
        -------
        data_transformed : torch.Tensor of shape (..., n_features, n_features)
            Transformed batch of SPD matrices
        """
        ctx.save_for_backward(data, matrix)
        return congruence_SPD(data, matrix)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Backward pass of the congruence of a batch of SPD matrices with an SPD matrix

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        grad_output : torch.Tensor of shape (..., n_features, n_features)
           Gradient of the loss with respect to the batch of transformed SPD matrices

        Returns
        -------
        grad_input_data : torch.Tensor of shape (..., n_features, n_features)
            Gradient of the loss with respect to the input batch of SPD matrices

        grad_input_bias : torch.Tensor of shape (n_features, n_features)
            Gradient of the loss with respect to the SPD matrix used for congruence
        """
        data, matrix = ctx.saved_tensors
        # return matrix @ grad_output @ matrix, torch.sum(
        #    2 * symmetrize(grad_output @ matrix @ data), dim=tuple(range(data.ndim - 2))
        # )
        return (
            matrix @ symmetrize(grad_output) @ matrix,
            2
            * symmetrize(
                torch.einsum(
                    "...ik,kl,...lj->ij", symmetrize(grad_output), matrix, data
                )
            ),
        )


def whitening(data: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """
    Whitening of a batch of SPD matrices with an SPD matrix
    (congruence with matrix inverse square root of SPD matrix).

    Parameters
    ----------
    data : torch.Tensor of shape (..., n_features, n_features)
        Batch of SPD matrices

    matrix : torch.Tensor of shape (n_features, n_features)
        SPD matrix

    Returns
    -------
    data_transformed : torch.Tensor of shape (..., n_features, n_features)
        Transformed batch of SPD matrices
    """
    inv_sqrtm_matrix, _, _ = inv_sqrtm_SPD(matrix)
    return congruence_SPD(data, inv_sqrtm_matrix)


class Whitening(Function):
    """
    Whitening of a batch of SPD matrices with an SPD matrix
    (congruence with matrix inverse square root of SPD matrix).
    """

    @staticmethod
    def forward(ctx, data: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the whitening of a batch of SPD matrices with an SPD matrix

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        data : torch.Tensor of shape (..., n_features, n_features)
            Batch of SPD matrices

        matrix : torch.Tensor of shape (n_features, n_features)
            SPD matrix

        Returns
        -------
        data_transformed : torch.Tensor of shape (..., n_features, n_features)
            Transformed batch of SPD matrices
        """
        inv_sqrtm_matrix, eigvals_matrix, eigvecs_matrix = inv_sqrtm_SPD(matrix)
        ctx.save_for_backward(data, eigvals_matrix, eigvecs_matrix, inv_sqrtm_matrix)
        return congruence_SPD(data, inv_sqrtm_matrix)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Backward pass of the whitening of a batch of SPD matrices with an SPD matrix

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        grad_output : torch.Tensor of shape (..., n_features, n_features)
            Gradient of the loss with respect to the batch of whitened SPD matrices

        Returns
        -------
        grad_input_data : torch.Tensor of shape (..., n_features, n_features)
            Gradient of the loss with respect to the input batch of SPD matrices

        grad_input_matrix : torch.Tensor of shape (n_features, n_features)
            Gradient of the loss with respect to the SPD matrix used for whitening
        """
        data, eigvals_matrix, eigvecs_matrix, inv_sqrtm_matrix = ctx.saved_tensors
        grad_input_data = inv_sqrtm_matrix @ symmetrize(grad_output) @ inv_sqrtm_matrix
        # syl_right = -torch.sum(
        #    2 * symmetrize(grad_input_data @ data @ inv_sqrtm_matrix),
        #    dim=tuple(range(data.ndim - 2)),
        # )
        syl_right = -2 * symmetrize(
            torch.einsum("...ik,...kl,lj->ij", grad_input_data, data, inv_sqrtm_matrix)
        )
        grad_input_matrix = solve_sylvester_SPD(
            torch.sqrt(eigvals_matrix), eigvecs_matrix, syl_right
        )
        return grad_input_data, grad_input_matrix


def coloring(data: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """
    Coloring of a batch of SPD matrices with an SPD matrix
    (congruence with the matrix square root of the SPD matrix)

    Parameters
    ----------
    data : torch.Tensor of shape (..., n_features, n_features)
        Batch of SPD matrices

    matrix : torch.Tensor of shape (n_features, n_features)
        SPD matrix

    Returns
    -------
    data_transformed : torch.Tensor of shape (..., n_features, n_features)
        Transformed batch of SPD matrices
    """
    matrix_sqrtm = sqrtm_SPD(matrix)[0]
    return congruence_SPD(data, matrix_sqrtm)


class Coloring(Function):
    """
    Coloring of a batch of SPD matrices with an SPD matrix
    (congruence with the matrix square root of the SPD matrix)
    """

    @staticmethod
    def forward(ctx, data: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the coloring of a batch of SPD matrices with an SPD matrix

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        data : torch.Tensor of shape (..., n_features, n_features)
            Batch of SPD matrices

        matrix : torch.Tensor of shape (n_features, n_features)
            SPD matrix

        Returns
        -------
        data_transformed : torch.Tensor of shape (..., n_features, n_features)
            Transformed batch of SPD matrices
        """
        matrix_sqrtm, eigvals_matrix, eigvecs_matrix = sqrtm_SPD(matrix)
        ctx.save_for_backward(data, eigvals_matrix, eigvecs_matrix, matrix_sqrtm)
        return congruence_SPD(data, matrix_sqrtm)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Backward pass of the coloring of a batch of SPD matrices with an SPD matrix

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        grad_output : torch.Tensor of shape (..., n_features, n_features)
            Gradient of the loss with respect to the batch of whitened SPD matrices

        Returns
        -------
        grad_input_data : torch.Tensor of shape (..., n_features, n_features)
            Gradient of the loss with respect to the input batch of SPD matrices

        grad_input_matrix : torch.Tensor of shape (n_features, n_features)
            Gradient of the loss with respect to the SPD matrix used for whitening
        """
        data, eigvals_matrix, eigvecs_matrix, matrix_sqrtm = ctx.saved_tensors
        grad_input_data = matrix_sqrtm @ symmetrize(grad_output) @ matrix_sqrtm
        syl_right = 2 * symmetrize(
            torch.einsum("...ik, kl, ...lj->ij", data, matrix_sqrtm, grad_output)
        )
        grad_input_matrix = solve_sylvester_SPD(
            torch.sqrt(eigvals_matrix), eigvecs_matrix, syl_right
        )
        return grad_input_data, grad_input_matrix


def congruence_fullrank(data: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """
    Forward pass of the congruence of a batch of SPD matrices with a full-rank matrix

    Parameters
    ----------
    data : torch.Tensor of shape (..., n_in, n_in)
        Batch of SPD matrices

    weight : torch.Tensor of shape (n_in, n_out)
        Rectangular matrix (e.g., weights),
        n_in >= n_out is expected

    Returns
    -------
    data_transformed : torch.Tensor of shape (..., n_out, n_out)
        Transformed batch of SPD matrices
    """
    assert weight.shape[-2] >= weight.shape[-1], (
        "weight must reduce the dimension of data, i.e., n_in >= n_out"
    )
    return weight.transpose(-1, -2) @ data @ weight


class CongruenceFullRank(Function):
    """
    Congruence of a batch of SPD matrices with a full-rank matrix
    """

    @staticmethod
    def forward(ctx, data: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the congruence of a batch of SPD matrices with a full-rank matrix

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        data : torch.Tensor of shape (..., n_in, n_in)
            Batch of SPD matrices

        weight : torch.Tensor of shape (n_out, n_in)
            Rectangular matrix (e.g., weights),
            n_in > n_out is expected

        Returns
        -------
        data_transformed : torch.Tensor of shape (..., n_out, n_out)
            Transformed batch of SPD matrices
        """
        ctx.save_for_backward(data, weight)
        return congruence_fullrank(data, weight)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Backward pass of the congruence of a batch of SPD matrices with a full-rank matrix

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        grad_output : torch.Tensor of shape (..., n_out, n_out)
            Gradient of the loss with respect to the batch of transformed SPD matrices

        Returns
        -------
        grad_input_data : torch.Tensor of shape (..., n_in, n_in)
            Gradient of the loss with respect to the input batch of SPD matrices

        grad_input_W : torch.Tensor of shape (n_in, n_out)
            Gradient of the loss with respect to the (full-rank) rectangular matrix W
        """
        data, weight = ctx.saved_tensors
        grad_input_data = weight @ grad_output @ weight.transpose(-1, -2)
        # grad_input_W = 2 * torch.sum(
        #    grad_output @ W @ data, dim=tuple(range(data.ndim - 2))
        # )
        grad_input_W = 2 * torch.einsum("...ik,kl,...lj->ij", data, weight, grad_output)
        return grad_input_data, grad_input_W


# --------------------------
# Symmetric Kronecker stuffs
# --------------------------
def sym_kron_coordinates_action(
    vectors: torch.Tensor, transformation_matrix: torch.Tensor
) -> torch.Tensor:
    """
    Product of a batch of vectors with the symmetric Kronecker product of a transformation matrix

    Parameters
    ----------
    vectors : torch.Tensor of shape (..., n_features*(n_features+1)//2)
        Batch of vectors

    transformation_matrix : torch.Tensor of shape (n_features, n_features)
        Non-singular matrix

    Returns
    -------
    transformed_vectors : torch.Tensor of shape (..., n_features*(n_features+1)//2)
        Batch of transformed vectors
    """
    n_features = transformation_matrix.shape[-1]
    vectors_mat = sym_coordinates_to_matrix(vectors, n_features)
    vectors_transf_mat = (
        transformation_matrix @ vectors_mat @ transformation_matrix.transpose(-2, -1)
    )
    return sym_matrix_to_coordinates(vectors_transf_mat)


class SymKronCoordinatesAction(Function):
    """
    Product of a batch of vectors with the symmetric Kronecker product of a transformation matrix
    """

    @staticmethod
    def forward(
        ctx, vectors: torch.Tensor, transformation_matrix: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass of the product of a batch of vectors with the symmetric Kronecker product of a transformation matrix

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        vectors : torch.Tensor of shape (..., n_features*(n_features+1)//2)
            Batch of vectors

        transformation_matrix : torch.Tensor of shape (n_features, n_features)
            Non-singular matrix

        Returns
        -------
        transformed_vectors : torch.Tensor of shape (..., n_features*(n_features+1)//2)
            Batch of transformed vectors
        """
        ctx.save_for_backward(vectors, transformation_matrix)
        return sym_kron_coordinates_action(vectors, transformation_matrix)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass of the product of a batch of vectors with the symmetric Kronecker product of a transformation matrix

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        grad_output : torch.Tensor of shape (..., n_features*(n_features+1)//2)
            Gradient of the loss w.r.t. the batch of transformed vectors

        Returns
        -------
        grad_input_vectors : torch.Tensor of shape (..., n_features*(n_features+1)//2)
            Gradient of the loss w.r.t. the input batch of vectors

        grad_input_transformation_matrix : torch.Tensor of shape (n_features, n_features)
            Gradient of the loss w.r.t. the input transformation matrix
        """
        vectors, transformation_matrix = ctx.saved_tensors
        n_features = transformation_matrix.shape[-1]
        grad_input_vectors = sym_kron_coordinates_action(
            grad_output, transformation_matrix.transpose(-2, -1)
        )
        grad_output_mat = sym_coordinates_to_matrix(grad_output, n_features)
        vectors_mat = sym_coordinates_to_matrix(vectors, n_features)
        grad_input_transformation_matrix = 2 * (
            grad_output_mat @ transformation_matrix.unsqueeze(0) @ vectors_mat
        ).sum(0)
        return grad_input_vectors, grad_input_transformation_matrix


def sym_kron_congruence(
    matrix: torch.Tensor, transformation_matrix: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Congruence of an SPD matrix with the symmetric Kronecker product of a transformation matrix, i.e.,
    .. math:: (A \boxtimes A) G (A \boxtimes A)^\top

    Parameters
    ----------
    matrix : torch.Tensor of shape (n_features*(n_features+1)//2, n_features*(n_features+1)//2)
        SPD matrix

    transformation_matrix : torch.Tensor of shape (n_features, n_features)
        Full-rank matrix

    Returns
    -------
    transformed_matrix : torch.Tensor of shape (n_features*(n_features+1)//2, n_features*(n_features+1)//2)
        Congruence of matrix with the symmetric Kronecker product of transformed_matrix.
        SPD matrix

    partially_transformed_matrix : torch.Tensor of shape (n_features*(n_features+1)//2, n_features*(n_features+1)//2)
        Product of symmetric Kronecker product of transformed_matrix with matrix, i.e., :math: `(A \boxtimes A) G`.
        Non-singular matrix
    """
    n_features = transformation_matrix.shape[-1]

    # apply (A \boxtimes A) column-wise -- same as row-wise since matrix is symmetric
    G_mat = sym_coordinates_to_matrix(
        matrix, n_features
    )  # (n_features*(n_features+1)//2, n_features, n_features)
    G_transf_mat = (
        transformation_matrix @ G_mat @ transformation_matrix.transpose(-2, -1)
    )
    G_transf_left = sym_matrix_to_coordinates(
        G_transf_mat
    )  # (n_features*(n_features+1)//2, n_features*(n_features+1)//2)

    # apply (A \boxtimes A)^\top row-wise = apply (A \boxtimes A) column-wise on G_transf_vec^\top
    G_transf_transp_mat = sym_coordinates_to_matrix(
        G_transf_left.transpose(-2, -1), n_features
    )  # (n_features*(n_features+1)//2, n_features, n_features)
    G_final_mat = (
        transformation_matrix
        @ G_transf_transp_mat
        @ transformation_matrix.transpose(-2, -1)
    )
    G_final = sym_matrix_to_coordinates(G_final_mat)

    return G_final, G_transf_left


class SymKronCongruence(Function):
    """
    Congruence of an SPD matrix with the symmetric Kronecker product of a transformation matrix, i.e.,
    .. math:: (A \boxtimes A) G (A \boxtimes A)^\top
    """

    @staticmethod
    def forward(
        ctx, matrix: torch.Tensor, transformation_matrix: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass of the congruence of an SPD matrix with the symmetric Kronecker product
        of a transformation matrix

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        matrix : torch.Tensor of shape (n_features*(n_features+1)//2, n_features*(n_features+1)//2)
            SPD matrix

        transformation_matrix : torch.Tensor of shape (n_features, n_features)
            Full-rank matrix

        Returns
        -------
        transformed_matrix : torch.Tensor of shape (n_features*(n_features+1)//2, n_features*(n_features+1)//2)
        """
        G_transf, G_transf_left = sym_kron_congruence(matrix, transformation_matrix)
        ctx.save_for_backward(matrix, transformation_matrix, G_transf_left)
        return G_transf

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Backward pass of the congruence of an SPD matrix with the symmetric Kronecker product
        of a transformation matrix

        Parameters
        ----------
        ctx : torch.autograd.function._ContextMethodMixin
            Context object to retrieve tensors saved during the forward pass

        grad_output : torch.Tensor of shape (n_features*(n_features+1)//2, n_features*(n_features+1)//2)
            Gradient of the loss with respect to the output of the congruence with the symmetric Kronecker product

        Returns
        -------
        grad_input_matrix : torch.Tensor of shape (n_features*(n_features+1)//2, n_features*(n_features+1)//2)
            Gradient of the loss with respect to the input SPD matrix

        grad_input_transformation_matrix : torch.Tensor of shape (n_features, n_features)
            Gradient of the loss with respect to the input transformation matrix
        """
        matrix, transformation_matrix, G_transf_left = ctx.saved_tensors
        n_features = transformation_matrix.shape[-1]

        # grad w.r.t. G
        grad_output_mat = sym_coordinates_to_matrix(grad_output, n_features)
        grad_G_transf_left = sym_matrix_to_coordinates(
            transformation_matrix.mT @ grad_output_mat @ transformation_matrix
        ).mT
        grad_G_transf_left_mat = sym_coordinates_to_matrix(
            grad_G_transf_left, n_features
        )
        grad_input_matrix = sym_matrix_to_coordinates(
            transformation_matrix.mT @ grad_G_transf_left_mat @ transformation_matrix
        )

        # grad w.r.t. A
        H_mat = sym_coordinates_to_matrix(G_transf_left.mT, n_features)
        grad_A2 = 2 * (
            grad_output_mat @ transformation_matrix.unsqueeze(0) @ H_mat
        ).sum(0)

        G_mat = sym_coordinates_to_matrix(matrix, n_features)
        grad_A1 = 2 * (
            grad_G_transf_left_mat @ transformation_matrix.unsqueeze(0) @ G_mat
        ).sum(0)

        return grad_input_matrix, grad_A1 + grad_A2
