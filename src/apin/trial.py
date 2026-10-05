"""End-to-end trial runner (Phases 1-6) on a single (transactions, sigma).

v1.1 additions (second review round):
  * Util_R / Util_R_all : realized utility on D' (reviewer R3, R5).
  * Priv is measured on the realized database D' (what an adversary mines).
  * End-to-end wall-clock of the full pipeline WITH safe sets (t_e2e_safe) and
    of the same pipeline WITHOUT safe sets, i.e. C = I (t_e2e_full), plus both
    LP-stage and end-to-end speedups (R3, R5).
  * Optional precomputed F (mined once per dataset) for large real benchmarks.
"""
from __future__ import annotations

import math
import random
import time

from apin.algorithms import (
    compute_safe_set,
    dependency_graph,
    mine_frequent_itemsets,
    realize,
    restrict_to_safe_set,
    solve_lp,
)
from apin.metrics import (
    SupportIndex,
    graph_density,
    graph_modularity,
    metric_dim_red,
    metric_fidelity,
    metric_privacy,
    metric_side_effects,
    metric_utility_lp,
    metric_utility_realized,
)

NAN = float("nan")


def default_eps(sigma: float) -> float:
    """Privacy margin rule of Section 7.6: eps = 0.01, or 0.1*sigma when
    sigma <= 0.01 (otherwise sigma - eps would be non-positive)."""
    return 0.01 if sigma > 0.01 else 0.1 * sigma


def sample_sensitive(F: dict, rng: random.Random, n_sensitive: int | None = None) -> set:
    """Sample 2-5 (or ``n_sensitive``) frequent itemsets of size 2-4."""
    candidates = sorted((X for X in F if 2 <= len(X) <= 4), key=lambda X: sorted(X))
    if not candidates:
        candidates = sorted(F.keys(), key=lambda X: sorted(X))
    if not candidates:
        return set()
    if n_sensitive is None:
        upper = min(5, len(candidates))
        n_sensitive = rng.randint(min(2, upper), upper)
    return set(rng.sample(candidates, min(n_sensitive, len(candidates))))


def run_one_trial(
    transactions: list,
    sigma: float,
    eps: float | None = None,
    n_sensitive: int | None = None,
    sensitive_itemsets: list | None = None,
    random_state: int | None = None,
    measure_fid: bool = True,
    also_full_lp: bool = True,
    also_full_pipeline: bool | None = None,
    full_max_F: int = 200000,
    F_pre: dict | None = None,
    t_mine_pre: float | None = None,
    extra_query_items: set | None = None,
    return_artifacts: bool = False,
    anchor_sensitive: bool = True,
) -> dict | None:
    """Run the framework once and return a dict of metrics.

    Parameters (new in v1.1)
    ------------------------
    also_full_pipeline : also run LP + realization with C = I (no safe sets)
        to report end-to-end speedup and the realized utility of the ablation.
        Defaults to the value of ``also_full_lp``.
    full_max_F : skip the no-safe-set pipeline when |F| exceeds this (NaN).
    F_pre, t_mine_pre : precomputed frequent itemsets and mining time.
    extra_query_items : analyst query items added to B (multi-query study).
    return_artifacts : if True, return (row, artifacts) with S, F, D', f'.
    """
    if eps is None:
        eps = default_eps(sigma)
    if also_full_pipeline is None:
        also_full_pipeline = also_full_lp
    rng = random.Random(random_state)
    items = sorted(set().union(*transactions)) if transactions else []
    if not items:
        return None
    m = len(transactions)

    # Phase 1: mining
    if F_pre is None:
        t0 = time.perf_counter()
        F = mine_frequent_itemsets(transactions, sigma)
        t_mine = time.perf_counter() - t0
    else:
        F, t_mine = F_pre, (t_mine_pre if t_mine_pre is not None else NAN)
    if not F:
        return None

    # Phase 2: dependency graph
    t0 = time.perf_counter()
    G = dependency_graph(F, items)
    t_graph = time.perf_counter() - t0
    rho = graph_density(G)
    Q = graph_modularity(G)

    # Sensitive itemsets
    S = set(sensitive_itemsets) if sensitive_itemsets is not None else sample_sensitive(F, rng, n_sensitive)
    if not S:
        return None
    B = set().union(*S) | set(extra_query_items or ())

    # Phase 4: safe set
    t0 = time.perf_counter()
    C = compute_safe_set(B, F, G, items)
    t_safe = time.perf_counter() - t0
    F_C = restrict_to_safe_set(F, C)
    S_in_C = {X for X in S if X <= C}

    # Phase 5: LP on the safe set
    t0 = time.perf_counter()
    fprime_C = solve_lp(F_C, S_in_C, sigma, eps, anchor_sensitive)
    t_lp_safe = time.perf_counter() - t0
    util_lp = metric_utility_lp(F_C, fprime_C, S_in_C)

    row = dict(
        n_items=len(items), n_trans=m, n_F=len(F), n_F_C=len(F_C), sigma=sigma, eps=eps,
        n_sensitive=len(S), rho=rho, Q=Q, size_C=len(C), DimRed=metric_dim_red(C, items),
        Util_LP=util_lp, anchor_sensitive=anchor_sensitive,
        t_mine=t_mine, t_graph=t_graph, t_safe=t_safe, t_lp_safe=t_lp_safe,
    )

    # Phase 6: realization
    D_real = None
    if measure_fid:
        t0 = time.perf_counter()
        D_real = realize(transactions, F_C, fprime_C, S_in_C, sigma, eps)
        t_realize = time.perf_counter() - t0
        idx = SupportIndex(D_real)
        side = metric_side_effects(D_real, F, S, sigma, idx)
        row.update(
            Priv=metric_privacy(D_real, S, sigma, idx),
            Fid=metric_fidelity(D_real, F_C, fprime_C, S_in_C, idx),
            Util_R=metric_utility_realized(D_real, F_C, S_in_C, idx),   # in scope (F_C)
            Util_R_all=metric_utility_realized(D_real, F, S, idx),      # all of F
            lost_pct=side["lost_pct"],
            max_sens_supp=max(idx.supp(X) for X in S),
            t_realize=t_realize,
        )
    else:
        row.update(Priv=NAN, Fid=NAN, Util_R=NAN, Util_R_all=NAN, lost_pct=NAN,
                   max_sens_supp=NAN, t_realize=NAN)
    row["t_e2e_safe"] = t_mine + t_graph + t_safe + t_lp_safe + row["t_realize"]

    # Ablation: identical pipeline with C = I (no safe-set restriction)
    t_lp_full = t_real_full = NAN
    util_r_full = NAN
    if (also_full_lp or also_full_pipeline) and len(F) <= full_max_F:
        t0 = time.perf_counter()
        try:
            fprime_full = solve_lp(F, S, sigma, eps, anchor_sensitive)
            t_lp_full = time.perf_counter() - t0
        except Exception:
            fprime_full = None
        if also_full_pipeline and measure_fid and fprime_full is not None:
            t0 = time.perf_counter()
            D_full = realize(transactions, F, fprime_full, S, sigma, eps)
            t_real_full = time.perf_counter() - t0
            util_r_full = metric_utility_realized(D_full, F, S)
    row.update(
        t_lp_full=t_lp_full, t_realize_full=t_real_full, Util_R_full=util_r_full,
        t_e2e_full=t_mine + t_lp_full + t_real_full,
    )
    row["Speedup"] = row["t_lp_full"] / t_lp_safe if t_lp_safe > 0 else NAN          # LP stage
    row["Speedup_E2E"] = (row["t_e2e_full"] / row["t_e2e_safe"]
                          if row["t_e2e_safe"] > 0 else NAN)
    for k in ("Speedup", "Speedup_E2E", "t_e2e_full"):
        if row[k] is None or (isinstance(row[k], float) and math.isinf(row[k])):
            row[k] = NAN

    if return_artifacts:
        return row, dict(S=S, F=F, C=C, F_C=F_C, fprime=fprime_C, D_real=D_real)
    return row
