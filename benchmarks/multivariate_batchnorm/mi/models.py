"""
SPDNet with one batch norm per block: [BiMap -> BN -> ReEig] x n_blocks -> LogEig -> vectorization -> Linear.

An arm names the batch norm of each block, <kind>-<geometry>[-<option>...], the blocks separated by ">":
- kind: what is normalized after the mean (names of the working note mbn-1-layer)
    NONE   no batch norm
    MEAN   nothing (Brooks et al. 2019)
    SCAL   scalar variance, scalar bias (Kobler et al. 2022), AI only
    GBWBN  scalar variance of the generalized Bures-Wasserstein metric (Wang et al. 2025), yetanotherspdnet main
    DIAG   variance of each coordinate, shrunk towards their mean (Ledoit-Wolf), diagonal bias
    LW     full covariance, Ledoit-Wolf estimate of the batch, full bias
    ADA    full covariance, running covariance mixed with the batch one, full bias
    SQRT   covariance of ADA, whitening matrix updated at rank K without d x d eigendecomposition, full bias
    SQRTR  SQRT, whitening matrix made symmetric again every REALIGN_EVERY batches
    SCALF  scalar variance, full bias
- geometry: AI, or SKL (symmetrized Kullback-Leibler)
- options
    after   batch norm after ReEig: BiMap -> ReEig -> BN (all the blocks)
    transport  parallel transport of the coordinates and of the tensor (norm_and_bias_mode of the layer), not whitening
    dim     SCALF-SKL: the normalized batch has dispersion d instead of 1 (tensor_scalar_mode of the layer)
    raw     DIAG: variances of the batch, without shrinkage (tensor_diagonal_mode of the layer)
    nomean  no learned mean (Gamma = I)
    kron    the tensor bias is vech(Z) -> vech(A Z A)
    head    one linear classifier per domain, on the last block; needs one batch norm per domain
Example of two blocks: SQRT-SKL>SQRT-SKL
"""

import copy

import torch
from torch import nn

from yetanotherspdnet.functions.spd_linalg import SymMatrixToCoordinates
from yetanotherspdnet.nn.base import BiMap, LogEig, ReEig
from yetanotherspdnet.nn.batchnorm import (
    BatchNormSPDDomain,
    BatchNormSPDMean,
    BatchNormSPDMeanMultivariateVariance,
    BatchNormSPDMeanScalarVariance,
)


MEANS = {"AI": "affine_invariant", "SKL": "geometric_arithmetic_harmonic"}
TENSORS = {
    "SCALF": {"tensor_format": "scalar"},
    "DIAG": {"tensor_format": "diagonal"},
    "LW": {"tensor_format": "full", "tensor_full_mode": "ledoit_wolf"},
    "ADA": {"tensor_format": "full", "tensor_full_mode": "adaptive_running"},
    "SQRT": {"tensor_format": "full", "tensor_full_mode": "sqrt"},
    "SQRTR": {"tensor_format": "full", "tensor_full_mode": "sqrt"},
}
OPTIONS = {"after", "transport", "dim", "raw", "nomean", "kron", "head"}
REALIGN_EVERY = 10


def parse(arm):
    """[(kind, geometry, options), ...], one per block"""
    blocks = []
    for block in arm.split(">"):
        kind, *options = block.split("-")
        geometry = options.pop(0) if options and options[0] in MEANS else ""
        assert set(options) <= OPTIONS, f"unknown option in {arm}"
        blocks.append((kind, geometry, options))
    return blocks


def make_batchnorm(kind, geometry, options, n, hp):
    """batch norm of n x n matrices with the hyperparameters hp (see train.py)"""
    if kind == "GBWBN":
        # copy of the main branch under another name, see condor/setup.sh
        from yetanotherspdnet_main.nn.batchnorm import (
            BatchNormSPDMeanScalarVariance as GBWBN,
        )

        return GBWBN(n, "bures_wasserstein", momentum=hp["beta"], bw_theta=hp["theta"])
    common = {"mean_type": MEANS[geometry], "momentum": hp["beta"], "mean_norm_only": "nomean" in options}
    if kind == "MEAN":
        return BatchNormSPDMean(n, **common)
    if kind == "SCAL":
        assert geometry == "AI"  # along the SKL curve, the rescaling leaves the cone
        return BatchNormSPDMeanScalarVariance(n, **common)
    dim = n * (n + 1) // 2
    common |= {
        "norm_and_bias_mode": "parallel_transport" if "transport" in options else "whitening",
        "tensor_momentum": hp["beta_tensor"],
        # total variance of the output at initialization: 1, or n
        "tensor_bias_init": ((n if hp["scale"] == "q" else 1) / dim) ** 0.5,
    }
    if kind in ("ADA", "SQRT", "SQRTR", "SCALF"):
        common["tensor_adaptive_momentum"] = hp["alpha"]
    if kind == "DIAG" and "raw" not in options:
        common["tensor_diagonal_mode"] = "ledoit_wolf"
    if kind == "SQRTR":
        common["tensor_realign_every"] = REALIGN_EVERY
    if "kron" in options:
        common["tensor_bias_format"] = "kronecker"
    if "dim" in options:
        common["tensor_scalar_mode"] = "dim"
    return BatchNormSPDMeanMultivariateVariance(n, **common, **TENSORS[kind])


class Net(nn.Module):
    def __init__(self, arm, n_channels, n_classes, hp, n_domains=None, bias_mode="shared"):
        """n_domains: one batch norm per domain, with its own statistics and biases shared or not, None: one for all"""
        super().__init__()
        specs, sizes = parse(arm), hp["sizes"]
        assert len(specs) == len(sizes), f"{arm}: {len(specs)} blocks, sizes {sizes}"
        self.bimaps = nn.ModuleList(BiMap(n_in, n_out) for n_in, n_out in zip([n_channels, *sizes], sizes))
        self.reeigs = nn.ModuleList(ReEig(eps=hp["eps"], dim=n) for n in sizes)
        self.batchnorms = nn.ModuleList()
        for (kind, geometry, options), n in zip(specs, sizes):
            if kind == "NONE":
                self.batchnorms.append(nn.Identity())
                continue
            batchnorm = make_batchnorm(kind, geometry, options, n, hp)
            if n_domains is not None:
                batchnorm = BatchNormSPDDomain(batchnorm, n_domains, bias_mode=bias_mode)
            self.batchnorms.append(batchnorm)
        self.after_reeig = any("after" in options for *_, options in specs)
        self.logeig = LogEig()
        self.linear = nn.Linear(sizes[-1] * (sizes[-1] + 1) // 2, n_classes, dtype=torch.float64)
        self.own_head = "head" in specs[-1][2]
        if self.own_head:
            self.linear = nn.ModuleList(copy.deepcopy(self.linear) for _ in range(n_domains))

    def batchnorm_input(self, X, domains, block):
        """input of the batch norm of a block"""
        for i in range(block + 1):
            X = self.bimaps[i](X)
            if self.after_reeig:
                X = self.reeigs[i](X)
            if i < block:
                X = self.batchnorm_output(X, domains, i)
        return X

    def batchnorm_output(self, X, domains, block):
        """output of the block from the input of its batch norm"""
        layer = self.batchnorms[block]
        X = layer(X, domains) if isinstance(layer, BatchNormSPDDomain) else layer(X)
        return X if self.after_reeig else self.reeigs[block](X)

    def forward(self, X, domains):
        last = len(self.bimaps) - 1
        X = self.batchnorm_output(self.batchnorm_input(X, domains, last), domains, last)
        # exact gradient, unlike nn.Vech whose backward doubles the off-diagonal entries
        X = SymMatrixToCoordinates.apply(self.logeig(X))
        if not self.own_head:
            return self.linear(X)
        out = X.new_empty(len(X), self.linear[0].out_features)
        for domain in torch.unique(domains).tolist():
            out[domains == domain] = self.linear[domain](X[domains == domain])
        return out

    def layers(self, block, domain):
        """batch norm of a block for a domain, [] without batch norm"""
        layer = self.batchnorms[block]
        if isinstance(layer, nn.Identity):
            return []
        return [layer.batchnorms[domain] if isinstance(layer, BatchNormSPDDomain) else layer]


def warm_up(layer, hp):
    """
    Momenta of the next training batch b of a layer: max(beta, 1 / b). The full and scalar formats already do it.
    """
    if hasattr(layer, "num_batches_tracked"):
        return
    layer.n_batches = getattr(layer, "n_batches", 0) + 1
    layer.momentum = max(hp["beta"], 1 / layer.n_batches)
    if getattr(layer, "tensor_momentum", None) is not None:
        layer.tensor_momentum = max(hp["beta_tensor"], 1 / layer.n_batches)
