"""Round-16 helpers for ordered sequential-PPS enumeration (new file)."""
from __future__ import annotations
import itertools
import numpy as np
from functools import lru_cache


def ordered_paths(weights, n):
    """All ordered without-replacement PPS sequences of length n: idx (N,n) int array, prob (N,)."""
    M = len(weights)
    w = np.asarray(weights, float)
    perms = np.array(list(itertools.permutations(range(M), n)), dtype=np.int64)
    p = np.ones(len(perms))
    drawn = np.zeros((len(perms), M), dtype=bool)
    for j in range(n):
        rem_w = w[None, :] * (~drawn)
        tot = rem_w.sum(1)
        p *= w[perms[:, j]] / tot
        drawn[np.arange(len(perms)), perms[:, j]] = True
    return perms, p


def pb_tail_table(pf, subsets_indicator_rows=None):
    pass


def plan_reject_prob_by_set(pf, n, rule):
    """Planning model: for each n-subset (as tuple sorted), planning P(reject | subset) under Y~Bern(pf).
    rule(f_distribution) ... we instead compute directly: returns dict mask -> value computed by caller."""
    raise NotImplementedError
