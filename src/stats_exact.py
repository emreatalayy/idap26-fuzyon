"""Exact permutation test for Spearman rho at small n, plus Holm/BH correction.

scipy.stats.spearmanr falls back to a t-distribution approximation for the
p-value, which is unreliable at n=5 (our modality-ablation faithfulness
tables). This module recomputes the exact two-sided permutation p-value by
enumerating all n! orderings, and provides Holm/Benjamini-Hochberg correction
so this table is held to the same standard as the paired-model significance
table (tab_sig.tex).
"""
import itertools
import numpy as np
from scipy.stats import spearmanr


def exact_spearman_p(x, y):
    """Exact two-sided permutation p-value for Spearman rho (small n, no ties)."""
    n = len(x)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    obs_rho, _ = spearmanr(x, y)
    rhos = np.array([spearmanr(x, y[list(perm)])[0] for perm in itertools.permutations(range(n))])
    two_sided = float(np.mean(np.abs(rhos) >= abs(obs_rho) - 1e-9))
    return obs_rho, two_sided


def holm(pvals):
    """Holm step-down adjusted p-values, same order as input."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running_max = max(running_max, val)
        adj[idx] = min(running_max, 1.0)
    return adj.tolist()


def benjamini_hochberg(pvals):
    """BH step-up adjusted p-values (FDR), same order as input."""
    m = len(pvals)
    order = np.argsort(pvals)[::-1]
    adj = np.empty(m)
    running_min = 1.0
    for rank, idx in enumerate(order):
        i = m - rank
        val = (m / i) * pvals[idx]
        running_min = min(running_min, val)
        adj[idx] = min(running_min, 1.0)
    return adj.tolist()
