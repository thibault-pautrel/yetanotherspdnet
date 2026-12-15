"""
Statistics of the batch norms used in evaluation ("policies"), obtained without gradient and without labels, from
trials given by batches (training trials, or the calibration trials of a new subject), with the final weights:
- "running": the moving averages of training, nothing recomputed;
- "batches": mean and tensor re-estimated by batches, averaged as the layer averages them (step 1 / k at batch k);
- "all": the same with all the trials as a single batch;
- "tensor": the running mean is kept, only the tensor (or scalar variance) is re-estimated, as with "batches".
"""

import torch

from yetanotherspdnet.nn.batchnorm import BatchNormSPDDomain
from yetanotherspdnet.nn.batchnorm_statistics import reestimate_layer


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
