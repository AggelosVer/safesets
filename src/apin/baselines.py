"""Baseline sanitization methods (Section 8.3), re-implemented for v1.1 so that
all methods run under the *same* 20-trial protocol, on the *same* databases and
the *same* sensitive itemsets (reviewers R3, R5).

  1. naive_deletion      : delete random transactions containing X (changes m).
  2. random_perturbation : remove random items of X from random supporting T.
  3. greedy_border       : greedy item removal with the side-effect score of
                           Algorithm 3 over all of F, target sigma - eps,
                           no LP and no safe set.
  4. lp_no_safe_set      : our LP + realization with C = I (ablation isolating
                           the effect of the safe-set restriction).
Our framework is row 5 (LP + realization on the safe set).
"""
from __future__ import annotations

import random
from typing import Iterable, Mapping, Sequence

from apin.algorithms import realize, solve_lp
from apin.metrics import SupportIndex, _rel_err_utility, metric_side_effects


def baseline_random_transaction_deletion(transactions, S, sigma, seed: int = 0) -> list[set]:
    """Delete random transactions containing each X in S until supp < sigma."""
    rng = random.Random(seed)
    Dp = [set(t) for t in transactions]
    for X in sorted(S, key=lambda X: sorted(X)):
        while True:
            idxs = [i for i, t in enumerate(Dp) if X <= t]
            if not idxs or len(idxs) / max(1, len(Dp)) < sigma:
                break
            del Dp[rng.choice(idxs)]
    return Dp


def baseline_random_perturbation(transactions, S, sigma, eps: float = 0.01, seed: int = 0) -> list[set]:
    """Remove a random item of X from random supporting transactions until
    supp(X) <= sigma - eps, for every X in S."""
    rng = random.Random(seed)
    Dp = [set(t) for t in transactions]
    m = len(Dp)
    for X in sorted(S, key=lambda X: sorted(X)):
        target = int((sigma - eps) * m + 1e-9)
        idxs = [i for i, t in enumerate(Dp) if X <= t]
        rng.shuffle(idxs)
        for i in idxs[: max(0, len(idxs) - target)]:
            Dp[i].discard(rng.choice(sorted(X & Dp[i])))
    return Dp


def baseline_greedy_border(transactions, F, S, sigma, eps) -> list[set]:
    """Greedy side-effect-minimizing item removal (no LP, no safe set)."""
    targets = {X: sigma - eps for X in S}
    return realize(transactions, F, targets, S, sigma, eps)


def baseline_lp_no_safe_set(transactions, F, S, sigma, eps, anchor_sensitive: bool = True) -> list[set]:
    """Our LP + realization with C = I (ablation)."""
    fprime = solve_lp(F, S, sigma, eps, anchor_sensitive)
    return realize(transactions, F, fprime, S, sigma, eps)


# Backwards-compatible name used in v1.0
baseline_border_no_safe = baseline_lp_no_safe_set


def evaluate_method_metrics(D_realized, F: Mapping, S: Iterable, sigma: float) -> dict[str, float]:
    """Priv, realized utility over F \\ S, and lost non-sensitive itemsets."""
    idx = SupportIndex(D_realized)
    S_set = set(S)
    priv = (100.0 * sum(1 for X in S_set if idx.supp(X) < sigma) / len(S_set)) if S_set else 100.0
    side = metric_side_effects(D_realized, F, S_set, sigma, idx)
    return dict(Priv=priv, Util_realized=_rel_err_utility(F, S_set, idx.supp), lost_pct=side["lost_pct"])
