"""
Synthetic data set in the format of export_bnci.py, built for a domain-specific anisotropic nuisance: the regime where
a whitening by domain should help.

Fisher vectors v = mu_c + z + nu N_s xi in R^d (d = n(n + 1) / 2): class means mu_c = delta u_c (u_c orthonormal,
shared by all domains), noise z ~ N(0, I), and a nuisance of k directions specific to domain s (N_s: k random
orthonormal columns, xi ~ N(0, I_k)), of standard deviation nu. Each domain maps them to SPD matrices at its own base
point G_s: X = G_s^(1/2) expm(sigma mat(v)) G_s^(1/2), mat: orthonormal coordinates to symmetric matrices.
A whitening by domain brings the nuisance down to the scale of the noise, a scalar normalization does not: with
a logistic regression shared by the domains on the tangent coordinates, the whitening by domain reaches 67 %,
the scalar and diagonal normalizations 43 and 45 % (default parameters).

Usage: python make_synthetic_domains.py [--out synthetic_domains.npz]
"""

import argparse

import numpy as np
from scipy.linalg import expm
from scipy.stats import ortho_group


def mat(v, n):
    """symmetric n x n matrix of the orthonormal coordinates v (off-diagonal terms scaled by 1/sqrt(2))"""
    S = np.zeros((n, n))
    S[np.triu_indices(n)] = v
    S = S + S.T - np.diag(np.diag(S))
    off = ~np.eye(n, dtype=bool)
    S[off] /= np.sqrt(2)
    return S


def make(n=8, n_domains=20, n_per_class=30, n_classes=4, k=6, nu=10.0, delta=2.0, sigma=0.05, seed=0):
    rng = np.random.default_rng(seed)
    d = n * (n + 1) // 2
    mu = delta * ortho_group.rvs(d, random_state=rng)[:n_classes]
    covs, labels, subjects = [], [], []
    for s in range(n_domains):
        N = nu * ortho_group.rvs(d, random_state=rng)[:k].T
        w, V = np.linalg.eigh(expm(mat(0.5 * rng.standard_normal(d), n)))
        G_half = (V * np.sqrt(w)) @ V.T
        for c in range(n_classes):
            for _ in range(n_per_class):
                v = mu[c] + rng.standard_normal(d) + N @ rng.standard_normal(k)
                covs.append(G_half @ expm(sigma * mat(v, n)) @ G_half)
                labels.append(c)
                subjects.append(s + 1)
    covs = np.array(covs)
    covs = (covs + covs.transpose(0, 2, 1)) / 2
    labels, subjects = np.array(labels), np.array(subjects)
    return {"covariances": covs, "labels": labels, "subjects": subjects, "sessions": np.zeros_like(labels)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="synthetic_domains.npz")
    args = parser.parse_args()
    data = make()
    np.savez(args.out, **data)
    print({k: v.shape for k, v in data.items()})
