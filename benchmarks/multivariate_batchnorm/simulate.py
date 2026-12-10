"""
Synthetic validation of the full variants of BatchNormSPDMeanMultivariateVariance.

Each batch has K Fisher vectors drawn from N(0, C*) at G*, mapped to SPD matrices by the return map of
the layer. The modes "ledoit_wolf" (LW), "adaptive" (ADA), "adaptive_running" (ADA_run) and "sqrt" (SQRT) see the
same batches, and so do the baselines: the diagonal variant (DIAG) and its scalar restriction (SCAL), which uses the
mean of the diagonal variances.
A normalization matrix W used at a point G (batch mean in training, running mean in inference)
is measured by e(W) = ||W C_G W^T - I||_F / sqrt(d), with C_G the transport of C* from G* to G.
"""

import math

import torch

from yetanotherspdnet.functions.spd_linalg import (
    inv_sqrtm_SPD,
    sym_kron_coordinates_action,
)
from yetanotherspdnet.nn.batchnorm import BatchNormSPDMeanMultivariateVariance
from yetanotherspdnet.random.spd import random_SPD


def white_matrix(P, M):
    """Dense whitening matrix of the "sqrt" mode, stored as a rotation P and a matrix M"""
    M_P = sym_kron_coordinates_action(M, P)
    return sym_kron_coordinates_action(M_P.transpose(-2, -1), P).transpose(-2, -1)


GEOMETRIES = {
    "AI": ("affine_invariant", {"n_iterations": 10}),
    "LE": ("log_euclidean", None),
    "SKL": ("geometric_arithmetic_harmonic", None),
}


MODES = {
    "LW": "ledoit_wolf",
    "ADA": "adaptive",
    "ADA_run": "adaptive_running",
    "SQRT": "sqrt",
    "DIAG": "diagonal",
}


def discrepancy(W: torch.Tensor, C: torch.Tensor) -> float:
    eye = torch.eye(C.shape[-1], dtype=C.dtype)
    return (torch.linalg.matrix_norm(W @ C @ W.T - eye) / math.sqrt(C.shape[-1])).item()


def _once_per_batch(fun):
    """fun(data, ...) computed once for a given data tensor"""
    cache = {}

    def wrapped(data, *args):
        if cache.get("data") is not data:
            cache.update(data=data, value=fun(data, *args))
        return cache["value"]

    return wrapped


def recorded_batches(n_batches: int, n_points: int = 40) -> list[int]:
    grid = torch.logspace(0, math.log10(n_batches), n_points).round().int().tolist()
    return sorted(set(grid) | {100, 200, n_batches})


def simulate(
    geometry: str,
    p: int,
    K: int,
    kappa: float = 100,
    shift: float = 0.0,
    n_batches: int = 2000,
    seed: int = 0,
    alpha: float = 0.1,
    beta: float = 0.01,
    scale: float = 0.15,
    modes: tuple[str, ...] = ("LW", "ADA", "ADA_run", "SQRT"),
) -> dict[str, list[float]]:
    """
    Returns e(W) at the recorded batches, for each mode, in training ("train|LW", ...) and inference
    ("inf|LW", ...). C* has condition number kappa and mean eigenvalue scale. If shift > 0, batch b is
    replaced by M_b X M_b^T, M_b = exp(shift A_b) with A_b Gaussian (batch-dependent means).
    """
    dtype = torch.float64
    g = torch.Generator().manual_seed(seed)

    def make(mode):
        return BatchNormSPDMeanMultivariateVariance(
            p,
            *GEOMETRIES[geometry],
            momentum=beta,
            norm_and_bias_mode="parallel_transport",
            tensor_format="diagonal" if mode == "diagonal" else "full",
            tensor_full_mode="adaptive_running" if mode == "diagonal" else mode,
            tensor_adaptive_momentum=alpha,
            dtype=dtype,
        )

    layers = {name: make(MODES[name]) for name in modes}
    # reference layer: return map and parallel transport of the geometry
    layer = make("adaptive_running")
    T = layer.transport_tensor_fun
    d = layer.dim
    # the layers see the same batches: compute the batch mean and Fisher vectors once
    for attr in ("mean_fun", "fisher_vec_fun"):
        shared = _once_per_batch(getattr(layer, attr))
        for lay in layers.values():
            setattr(lay, attr, shared)
    G_star = random_SPD(p, cond=10, dtype=dtype, generator=g)
    C_star = random_SPD(d, cond=kappa, dtype=dtype, generator=g)
    C_star = C_star * scale * d / torch.trace(C_star)
    L_star = torch.linalg.cholesky(C_star)
    record = set(recorded_batches(n_batches))
    names = list(layers) + (["SCAL"] if "DIAG" in layers else [])
    out = {f"{phase}|{name}": [] for phase in ("train", "inf") for name in names}
    for b in range(1, n_batches + 1):
        z = torch.randn(K, d, dtype=dtype, generator=g) @ L_star.T
        X = layer.coordinates_to_SPD_fun(z, G_star)
        if shift > 0:
            M = torch.linalg.matrix_exp(
                shift * torch.randn(p, p, dtype=dtype, generator=g)
            )
            X = M @ X @ M.T
        with torch.no_grad():
            for name, lay in layers.items():
                (G, tensor), parameters_batch, _ = lay._get_norm_parameters(X)
                lay._update_running_parameters((G, tensor), parameters_batch)
                lay.training_step += 1
                if b not in record:
                    continue
                running = (
                    (lay.running_rotation, lay.running_whiteTensor)
                    if lay.is_sqrt
                    else lay.running_covTensor
                )
                for phase, G_phase, tensor_phase in (
                    ("train", G, tensor),
                    ("inf", lay.running_mean, running),
                ):
                    C = T(C_star, G_star, G_phase)
                    if name == "DIAG":
                        out[f"{phase}|DIAG"].append(
                            discrepancy(torch.diag(tensor_phase.rsqrt()), C)
                        )
                        out[f"{phase}|SCAL"].append(
                            discrepancy(
                                tensor_phase.mean().rsqrt() * torch.eye(d, dtype=dtype),
                                C,
                            )
                        )
                    else:
                        W = (
                            white_matrix(*tensor_phase[:2])
                            if lay.is_sqrt
                            else inv_sqrtm_SPD(tensor_phase)[0]
                        )
                        out[f"{phase}|{name}"].append(discrepancy(W, C))
    return out
