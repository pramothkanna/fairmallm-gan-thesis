# -*- coding: utf-8 -*-
"""
real_pool.py -- small real training pools for the data-scarce setting (v4)
=========================================================================
The proposal motivates the LLM generator by data efficiency: LLM generators work from a handful of examples,
CTGAN-type models need much more data. v4 gives every method ONLY a small pool of n real training students.

scarce_pool(d, tr, n, seed) draws that pool once, deterministically:
  * only from the frozen TRAINING split (never validation or test students)
  * stratified by module x gender x outcome (28 cells), proportional to the training data
    (largest-remainder rounding), at least one student in every cell that exists in the training data
  * the same (n, seed) always gives the same students, in every script (generator, post-processing,
    tuning, CTGAN, evaluation), so all methods see exactly the same real students.
"""
import numpy as np
from common import module_index

POOL_SEED = 0          # fixed for v4; the pool is drawn once and shared by every method


def cells_of(d, idx):
    G = module_index(d["static"]["code_module"].values[idx]).astype(int)
    return G * 4 + d["S"][idx].astype(int) * 2 + d["y"][idx].astype(int)


def scarce_pool(d, tr, n, seed=POOL_SEED):
    """indices (into d) of n real training students, stratified by module x gender x outcome."""
    tr = np.asarray(tr)
    if n is None or n <= 0 or n >= len(tr):
        return np.sort(tr)
    c = cells_of(d, tr)
    labs, cnt = np.unique(c, return_counts=True)
    if n < len(labs):
        raise ValueError(f"n={n} is smaller than the number of module x gender x outcome cells ({len(labs)})")
    exact = cnt / cnt.sum() * n
    k = np.maximum(np.floor(exact).astype(int), 1)
    # largest remainder until the total is n (taking from the largest cells if the minimum of 1 overshoots)
    while k.sum() < n:
        rem = exact - k
        k[np.argmax(rem)] += 1
    while k.sum() > n:
        rem = exact - k
        j = np.argmin(np.where(k > 1, rem, np.inf))
        k[j] -= 1
    rng = np.random.default_rng(seed)
    out = [rng.choice(tr[c == lab], kk, replace=False) for lab, kk in zip(labs, k)]
    return np.sort(np.concatenate(out))


def pool_summary(d, pool, tr):
    """small dict for logs: size, cells, shares in the pool vs the whole training split."""
    cp, ct = cells_of(d, pool), cells_of(d, tr)
    return dict(n=int(len(pool)), cells=int(len(np.unique(cp))), cells_train=int(len(np.unique(ct))),
                min_cell=int(np.bincount(cp).max() and np.unique(cp, return_counts=True)[1].min()),
                female=float(d["S"][pool].mean()), female_train=float(d["S"][tr].mean()),
                at_risk=float(d["y"][pool].mean()), at_risk_train=float(d["y"][tr].mean()))
