"""Baseline sanitization methods for comparison (Section 9.7 of the manuscript).

Three baselines are implemented:
  1. Random transaction deletion.
  2. Random item perturbation.
  3. Border-based hiding without safe sets (LP+Realize but with C = I).

Each takes (transactions, sensitive_set, sigma) and returns a sanitized
transaction list. evaluate_method_metrics computes Priv and a realized-utility
metric so all four methods (these three plus Ours) can be tabulated together.
"""
from __future__ import annotations

import random
from typing import Iterable, Mapping, Sequence

from apin.algorithms import realize, solve_lp
from apin.metrics import support


def baseline_random_transaction_deletion(
    transactions: Sequence[Iterable],
    S: Iterable[frozenset],
    sigma: float,
    seed: int = 0,
) -> list[set]:
    """Delete random transactions containing each X ∈ S until supp < σ."""
    rng = random.Random(seed)
    Dp = [set(t) for t in transactions]
    for X in S:
        while True:
            idxs = [i for i, t in enumerate(Dp) if X.issubset(t)]
            if len(idxs) / max(1, len(Dp)) < sigma:
                break
            if not idxs:
                break
            del Dp[rng.choice(idxs)]
    return Dp


def baseline_random_perturbation(
    transactions: Sequence[Iterable],
    S: Iterable[frozenset],
    sigma: float,
    max_iters: int = 10000,
    seed: int = 0,
) -> list[set]:
    """Randomly remove items from random transactions until S is hidden."""
    rng = random.Random(seed)
    Dp = [set(t) for t in transactions]
    iters = 0
    while iters < max_iters:
        bad = [X for X in S if support(X, Dp) >= sigma]
        if not bad:
            break
        X = rng.choice(bad)
        candidates = [t for t in Dp if X.issubset(t)]
        if not candidates:
            break
        T = rng.choice(candidates)
        item_to_drop = rng.choice(list(X & T))
        T.discard(item_to_drop)
        iters += 1
    return Dp


def baseline_border_no_safe(
    transactions: Sequence[Iterable],
    F: Mapping[frozenset, float],
    S: Iterable[frozenset],
    sigma: float,
    eps: float,
) -> list[set]:
    """Same LP + Realize pipeline as Ours, but with C = I (no safe-set restriction).

    This isolates the contribution of the safe-set step: any speedup or
    quality difference between Ours and this baseline is due solely to the
    safe-set restriction, not to LP optimization.
    """
    fprime = solve_lp(F, S, sigma, eps)
    return realize(transactions, F, fprime, S, sigma, eps)


def evaluate_method_metrics(
    D_realized: Sequence[Iterable],
    F: Mapping[frozenset, float],
    S: Iterable[frozenset],
    sigma: float,
) -> dict[str, float]:
    """Compute Priv and a realized-utility (Util_realized = 1 - mean rel.error)."""
    S_set = set(S)
    nonsens = [X for X in F if X not in S_set]
    if not nonsens:
        util = 100.0
    else:
        util_err = 0.0
        for X in nonsens:
            f = F[X]
            sp = support(X, D_realized)
            if f > 0:
                util_err += abs(sp - f) / f
        util = (1 - util_err / len(nonsens)) * 100.0
    if not S_set:
        priv = 100.0
    else:
        priv = (
            sum(1 for X in S_set if support(X, D_realized) < sigma)
            / len(S_set)
            * 100.0
        )
    return dict(Priv=priv, Util_realized=util)
