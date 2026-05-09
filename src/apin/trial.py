"""End-to-end trial runner: Phases 1-6 on a single (transactions, sigma).

Returns one row of metrics per call. Used by all experiment scripts.
"""
from __future__ import annotations

import random
import time

import numpy as np

from apin.algorithms import (
    compute_safe_set,
    dependency_graph,
    mine_frequent_itemsets,
    realize,
    restrict_to_safe_set,
    solve_lp,
)
from apin.metrics import (
    graph_density,
    graph_modularity,
    metric_dim_red,
    metric_fidelity,
    metric_privacy,
    metric_utility_lp,
)


def run_one_trial(
    transactions: list,
    sigma: float,
    eps: float = 0.01,
    n_sensitive: int | None = None,
    sensitive_itemsets: list | None = None,
    random_state: int | None = None,
    measure_fid: bool = True,
    also_full_lp: bool = True,
) -> dict | None:
    """Run Phases 1-6 of the framework once.

    Parameters
    ----------
    transactions : list of sets / iterables.
    sigma : minimum support threshold.
    eps : LP privacy margin.
    n_sensitive : if not None, sample exactly this many sensitive itemsets.
    sensitive_itemsets : if provided, use these (overrides n_sensitive).
    random_state : RNG seed for the sensitive-itemset sample.
    measure_fid : run the realization step and compute Fid + Priv.
    also_full_lp : also solve the LP on the full F (no safe-set restriction)
        so that Speedup can be reported.

    Returns
    -------
    dict of metrics, or None if mining produced no frequent itemsets.
    """
    rng = random.Random(random_state)
    items = sorted(set().union(*transactions)) if transactions else []
    if not items:
        return None

    # --- Phase 1: mining --------------------------------------------------
    t0 = time.perf_counter()
    F = mine_frequent_itemsets(transactions, sigma)
    t_mine = time.perf_counter() - t0
    if not F:
        return None

    # --- Phase 2: dependency graph (proxy for borders) -------------------
    G = dependency_graph(F, items)
    rho = graph_density(G)
    Q = graph_modularity(G)

    # --- Pick sensitive itemsets -----------------------------------------
    if sensitive_itemsets is None:
        candidates = [X for X in F if 2 <= len(X) <= 4]
        if not candidates:
            candidates = list(F.keys())
        if not candidates:
            return None
        if n_sensitive is None:
            upper = min(5, len(candidates))
            lower = min(2, upper)
            n_sensitive = rng.randint(lower, upper)
        n_sensitive = min(n_sensitive, len(candidates))
        S = set(rng.sample(candidates, n_sensitive))
    else:
        S = set(sensitive_itemsets)

    B = set().union(*S) if S else set()

    # --- Phase 4: safe set ------------------------------------------------
    t0 = time.perf_counter()
    C = compute_safe_set(B, F, G, items)
    t_safe = time.perf_counter() - t0

    F_C = restrict_to_safe_set(F, C)
    S_in_C = {X for X in S if set(X).issubset(C)}

    # --- Phase 5: LP on safe set ----------------------------------------
    t0 = time.perf_counter()
    fprime_C = solve_lp(F_C, S_in_C, sigma, eps)
    t_lp_safe = time.perf_counter() - t0

    # Optional: full-space LP for speedup measurement
    if also_full_lp:
        t0 = time.perf_counter()
        try:
            _fprime_full = solve_lp(F, S, sigma, eps)
            t_lp_full = time.perf_counter() - t0
        except Exception:
            t_lp_full = float("nan")
    else:
        t_lp_full = float("nan")

    util_lp = metric_utility_lp(F_C, fprime_C, S_in_C)

    # --- Phase 6: realize ------------------------------------------------
    if measure_fid:
        t0 = time.perf_counter()
        D_realized = realize(transactions, F_C, fprime_C, S_in_C, sigma, eps)
        t_realize = time.perf_counter() - t0
        priv = metric_privacy(D_realized, S, sigma)
        fid = metric_fidelity(D_realized, F_C, fprime_C, S_in_C)
    else:
        t_realize = float("nan")
        priv = 100.0  # by LP construction (no realization gap measured)
        fid = float("nan")

    speedup = (
        t_lp_full / t_lp_safe
        if t_lp_safe > 0 and not np.isnan(t_lp_full)
        else float("nan")
    )

    return dict(
        n_items=len(items),
        n_trans=len(transactions),
        n_F=len(F),
        n_F_C=len(F_C),
        sigma=sigma,
        eps=eps,
        n_sensitive=len(S),
        rho=rho,
        Q=Q,
        size_C=len(C),
        DimRed=metric_dim_red(C, items),
        Util_LP=util_lp,
        Priv=priv,
        Fid=fid,
        Speedup=speedup,
        t_mine=t_mine,
        t_safe=t_safe,
        t_lp_safe=t_lp_safe,
        t_lp_full=t_lp_full,
        t_realize=t_realize,
    )
