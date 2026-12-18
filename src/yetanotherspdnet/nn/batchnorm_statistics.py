"""
Re-estimation of the running statistics of the SPD batch norms with the final weights, without gradient. It removes the
lag of the moving averages, and adapts a model to new data or to a new domain, without labels.

Policies:
- "batches": mean and tensor re-estimated by batches, averaged as the layer averages them (step 1 / k at batch k);
- "all": the same with all the samples as a single batch;
- "tensor": the running mean is kept, only the tensor (or scalar variance) is re-estimated, as with "batches".

Example: reestimate(model, [(X_1,), (X_2,)]), or with one batch norm per domain reestimate(model, [(X_1, domains_1), ...])
"""

import torch

from ..functions.covariance import LedoitWolfCovariance
from ..functions.spd_linalg import inv_sqrtm_SPD
from .batchnorm import (
    BatchNormSPDBase,
    BatchNormSPDDomain,
    BatchNormSPDMeanMultivariateVariance,
)


def orthogonal_factor(layer, mean):
    """Q of the whitening matrix Q C^(-1/2) of the "sqrt" mode, transported from its running mean to mean"""
    P = layer._transport_rotation(layer.running_mean, mean) @ layer.running_rotation
    eye = torch.eye(layer.dim, dtype=mean.dtype, device=mean.device)
    U, _, Vh = torch.linalg.svd(
        layer._tensor_norm_white(eye, (P, layer.running_whiteTensor)).T
    )
    return U @ Vh


@torch.no_grad()
def common_rotation(layers):
    """
    "sqrt" mode with one batch norm per domain: (orthogonal factor of the mean of the Q of the domains, at the learned mean,
    average tr(Q) / d). Q drifts for each domain, while the biases and the head are shared. tr(Q) / d is 1 for Q = I,
    about 0 for an unrelated rotation
    """
    total, trace = 0, 0.0  # without stacking the d x d matrices of all the domains
    for layer in layers:
        Q = orthogonal_factor(layer, layer.Covbias)
        total, trace = total + Q, trace + torch.diagonal(Q).mean().item()
    U, _, Vh = torch.linalg.svd(total / len(layers))
    return U @ Vh, trace / len(layers)


def start_from(layer, Q):
    """The batch norm of a new domain takes the rotation Q of common_rotation instead of the identity, before reestimate_layer"""
    layer.running_mean = layer.Covbias.clone()
    layer.running_rotation = torch.eye(layer.n_features, dtype=Q.dtype, device=Q.device)
    layer.running_whiteTensor = Q


def _reestimate_full(layer, batches):
    """
    "adaptive", "adaptive_running" and "sqrt" modes: mean of the batch means along the curve of the layer, covariance of the Fisher vectors at their batch
    means, transported to this mean. Ledoit-Wolf estimate: the sample covariance is singular with fewer trials than
    dimensions, and the two are close with many trials.
    "sqrt" mode: the whitening matrix becomes Q C^(-1/2), with the orthogonal factor Q of the trained one, transported to the
    new mean: the bias and the head were trained in the frame of Q. A new domain has Q = I, or the Q of start_from
    """
    means = [layer.mean_fun(batch) for batch in batches]
    mean = means[0]
    for k, batch_mean in enumerate(means[1:], 2):
        mean = layer.geodesic_fun(mean, batch_mean, 1 / k)
    S = [
        layer.coordinates_transport_fun(
            layer.fisher_vec_fun(batch, batch_mean), batch_mean, mean
        )
        for batch, batch_mean in zip(batches, means)
    ]
    C = LedoitWolfCovariance.apply(torch.cat(S))
    if layer.is_sqrt:
        layer.running_whiteTensor = orthogonal_factor(layer, mean) @ inv_sqrtm_SPD(C)[0]
        layer.running_rotation = torch.eye(
            layer.n_features, dtype=C.dtype, device=C.device
        )
    else:
        layer.running_covTensor = C
    layer.running_mean = mean


def _reestimate_by_layer(layer, batches):
    """Other batch norms: their own update of the running statistics, with momentum 1 / k at batch k"""
    multivariate = isinstance(layer, BatchNormSPDMeanMultivariateVariance)
    momenta = ("momentum", "tensor_momentum") if multivariate else ("momentum",)
    saved = {name: getattr(layer, name) for name in (*momenta, "training_step")}
    if hasattr(layer, "num_batches_tracked"):
        layer.num_batches_tracked.zero_()
    layer.train()
    for k, batch in enumerate(batches, 1):
        for name in momenta:
            setattr(layer, name, 1 / k)
        if k == 2 and hasattr(layer, "prior_batches"):
            layer.prior_batches.zero_()
        layer(batch)
    for name, value in saved.items():
        setattr(layer, name, value)


@torch.no_grad()
def reestimate_layer(layer, batches, policy="batches"):
    """Statistics of a batch norm from its inputs, given by batches, according to policy (see the module docstring)"""
    if policy == "all":
        batches = [torch.cat(batches)]
    running_mean = layer.running_mean.clone()
    tensor_format = getattr(layer, "tensor_format", None)
    if tensor_format == "full" and layer.tensor_full_mode != "ledoit_wolf":
        _reestimate_full(layer, batches)
    else:
        _reestimate_by_layer(layer, batches)
    if policy == "tensor":
        if getattr(layer, "is_sqrt", False):
            layer.running_rotation = (
                layer._transport_rotation(layer.running_mean, running_mean)
                @ layer.running_rotation
            )
        elif tensor_format is not None:
            layer.running_covTensor = layer.transport_tensor_fun(
                layer.running_covTensor, layer.running_mean, running_mean
            )
        layer.running_mean = running_mean
    layer.eval()


@torch.no_grad()
def reestimate(model, batches, policy="batches"):
    """
    Statistics of every SPD batch norm of model, one after the other, the previous ones in evaluation mode.
    batches: list of the arguments of model, as tuples, with at least 2 samples of each domain present in a batch.
    With one batch norm per domain, only the ones of the domains of batches change, possibly new domains.
    The model is left in evaluation mode
    """
    model.eval()
    domain_layers = [m for m in model.modules() if isinstance(m, BatchNormSPDDomain)]
    inside = {id(layer) for block in domain_layers for layer in block.batchnorms}
    blocks = [
        m
        for m in model.modules()
        if isinstance(m, (BatchNormSPDDomain, BatchNormSPDBase)) and id(m) not in inside
    ]
    seen = [block.domains_seen.clone() for block in domain_layers]
    for block in domain_layers:
        block.domains_seen.fill_(True)
    for block in blocks:
        inputs = {}

        def store(layer, args, inputs=inputs):
            inputs.setdefault(layer, []).append(args[0])

        layers = block.batchnorms if isinstance(block, BatchNormSPDDomain) else [block]
        hooks = [layer.register_forward_pre_hook(store) for layer in layers]
        try:
            for batch in batches:
                model(*batch)
        finally:
            for hook in hooks:
                hook.remove()
        for layer, own in inputs.items():
            reestimate_layer(layer, own, policy)
        if isinstance(block, BatchNormSPDDomain):
            before = seen[[b is block for b in domain_layers].index(True)]
            block.domains_seen = before | torch.tensor(
                [layer in inputs for layer in block.batchnorms], device=before.device
            )
