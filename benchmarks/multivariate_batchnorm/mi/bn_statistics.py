"""
Statistics of the batch norms used in evaluation ("policies"), obtained without gradient and without labels, from
trials given by batches (training trials, or the calibration trials of a new subject), with the final weights:
- "running": the moving averages of training, nothing recomputed;
- "batches": mean and tensor re-estimated by batches, averaged as the layer averages them (step 1 / k at batch k);
- "all": the same with all the trials as a single batch;
- "tensor": the running mean is kept, only the tensor (or scalar variance) is re-estimated, as with "batches".
"""

import torch

from yetanotherspdnet.functions.covariance import LedoitWolfCovariance
from yetanotherspdnet.functions.spd_linalg import inv_sqrtm_SPD
from yetanotherspdnet.nn.batchnorm import (
    BatchNormSPDDomain,
    BatchNormSPDMeanMultivariateVariance,
)


def orthogonal_factor(layer, mean):
    """Q of the whitening matrix Q C^(-1/2) of SQRT, transported from its running mean to mean"""
    P = layer._transport_rotation(layer.running_mean, mean) @ layer.running_rotation
    eye = torch.eye(layer.dim, dtype=mean.dtype, device=mean.device)
    U, _, Vh = torch.linalg.svd(layer._tensor_norm_white(eye, (P, layer.running_whiteTensor)).T)
    return U @ Vh


@torch.no_grad()
def common_rotation(layers):
    """
    SQRT with one batch norm per subject: (orthogonal factor of the mean of the Q of the subjects, at the learned mean,
    average tr(Q) / d). Q drifts for each subject, while the biases and the head are shared. tr(Q) / d is 1 for Q = I,
    about 0 for an unrelated rotation
    """
    Q = torch.stack([orthogonal_factor(layer, layer.Covbias) for layer in layers])
    U, _, Vh = torch.linalg.svd(Q.mean(0))
    return U @ Vh, torch.diagonal(Q, dim1=1, dim2=2).mean().item()


def start_from(layer, Q):
    """the batch norm of a new subject takes the rotation Q of common_rotation instead of the identity"""
    layer.running_mean = layer.Covbias.clone()
    layer.running_rotation = torch.eye(layer.n_features, dtype=Q.dtype, device=Q.device)
    layer.running_whiteTensor = Q


def reestimate_full(layer, batches):
    """
    ADA and SQRT: mean of the batch means along the curve of the layer, covariance of the Fisher vectors at their batch
    means, transported to this mean. Ledoit-Wolf estimate: the sample covariance is singular with fewer trials than
    dimensions, and the two are close with many trials.
    SQRT: the whitening matrix becomes Q C^(-1/2), with the orthogonal factor Q of the trained one, transported to the
    new mean: the bias and the head were trained in the frame of Q. A new subject with its own batch norm has Q = I, or the Q of start_from
    """
    means = [layer.mean_fun(batch) for batch in batches]
    mean = means[0]
    for k, batch_mean in enumerate(means[1:], 2):
        mean = layer.geodesic_fun(mean, batch_mean, 1 / k)
    S = [
        layer.coordinates_transport_fun(layer.fisher_vec_fun(batch, batch_mean), batch_mean, mean)
        for batch, batch_mean in zip(batches, means)
    ]
    C = LedoitWolfCovariance.apply(torch.cat(S))
    if layer.is_sqrt:
        layer.running_whiteTensor = orthogonal_factor(layer, mean) @ inv_sqrtm_SPD(C)[0]
        layer.running_rotation = torch.eye(layer.n_features, dtype=C.dtype, device=C.device)
    else:
        layer.running_covTensor = C
    layer.running_mean = mean


def reestimate_by_layer(layer, batches):
    """other batch norms: their own update of the running statistics, with momentum 1 / k at batch k"""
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
    layer.eval()


def reestimate_layer(layer, batches, policy):
    """statistics of a batch norm from its training inputs, given by batches"""
    if policy == "all":
        batches = [torch.cat(batches)]
    running_mean = layer.running_mean.clone()
    tensor_format = getattr(layer, "tensor_format", None)
    if tensor_format == "full" and layer.tensor_full_mode != "ledoit_wolf":
        reestimate_full(layer, batches)
    else:
        reestimate_by_layer(layer, batches)
    if policy == "tensor":
        if getattr(layer, "is_sqrt", False):
            layer.running_rotation = (
                layer._transport_rotation(layer.running_mean, running_mean) @ layer.running_rotation
            )
        elif tensor_format is not None:
            layer.running_covTensor = layer.transport_tensor_fun(
                layer.running_covTensor, layer.running_mean, running_mean
            )
        layer.running_mean = running_mean


@torch.no_grad()
def reestimate(model, X, domains, batches, policy):
    """
    Statistics of the batch norms of model according to policy, block after block, the previous batch norms in
    evaluation mode. batches: list of indices of trials. One batch norm per domain: each batch has a single domain, and
    only the batch norms of these domains change
    """
    if policy == "running":
        return
    model.eval()
    domain_of = [int(domains[batch[0]]) for batch in batches]
    for block, batchnorm in enumerate(model.batchnorms):
        per_domain = isinstance(batchnorm, BatchNormSPDDomain)
        if per_domain:
            batchnorm.domains_seen[domain_of] = True
        inputs = [model.batchnorm_input(X[batch], domains[batch], block) for batch in batches]
        for d in sorted(set(domain_of)) if per_domain else [0]:
            own = [Z for Z, domain in zip(inputs, domain_of) if domain == d or not per_domain]
            for layer in model.layers(block, d):
                reestimate_layer(layer, own, policy)
