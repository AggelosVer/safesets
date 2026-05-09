"""Metrics: support, graph density, modularity, DimRed, Util_LP, Priv, Fid.

These mirror Section 9 (Experimental Evaluation) and Section 8.4
(Realization fidelity) of the revised manuscript.
"""
from __future__ import annotations

from typing import Iterable, Mapping, Sequence

import networkx as nx

# Optional: python-louvain for modularity
try:
    import community as community_louvain  # type: ignore
    HAS_LOUVAIN = True
except ImportError:
    HAS_LOUVAIN = False


def support(X: frozenset, D: Sequence[Iterable]) -> float:
    """Empirical support of itemset X in transaction list D."""
    if len(D) == 0:
        return 0.0
    return sum(1 for t in D if X.issubset(t)) / len(D)


def graph_density(G: nx.Graph) -> float:
    """ρ = 2|E| / (n(n-1))."""
    n = G.number_of_nodes()
    if n < 2:
        return 0.0
    return 2 * G.number_of_edges() / (n * (n - 1))


def graph_modularity(G: nx.Graph) -> float:
    """Best-partition modularity Q via Louvain. 0.0 if no edges or no Louvain."""
    if G.number_of_edges() == 0 or not HAS_LOUVAIN:
        return 0.0
    try:
        part = community_louvain.best_partition(G, random_state=0)
        return community_louvain.modularity(part, G)
    except Exception:
        return 0.0


def metric_dim_red(C: set, items: Sequence) -> float:
    """DimRed = (1 - |C|/n) × 100%."""
    return (1 - len(C) / len(items)) * 100.0


def metric_utility_lp(
    F_C: Mapping[frozenset, float],
    fprime: Mapping[frozenset, float],
    S: Iterable[frozenset],
) -> float:
    """LP utility on F_C \\ S, as in Section 9.3 of the manuscript."""
    S_set = set(S)
    nonsens = [X for X in F_C if X not in S_set]
    if not nonsens:
        return 100.0
    err = 0.0
    for X in nonsens:
        f = F_C[X]
        fp = fprime.get(X, 0.0)
        if f > 0:
            err += abs(fp - f) / f
    return (1 - err / len(nonsens)) * 100.0


def metric_privacy(
    D_realized: Sequence[Iterable], S: Iterable[frozenset], sigma: float
) -> float:
    """Fraction of sensitive itemsets actually below σ in the realized DB."""
    S_list = list(S)
    if not S_list:
        return 100.0
    hidden = sum(1 for X in S_list if support(X, D_realized) < sigma)
    return hidden / len(S_list) * 100.0


def metric_fidelity(
    D_realized: Sequence[Iterable],
    F_C: Mapping[frozenset, float],
    fprime: Mapping[frozenset, float],
    S: Iterable[frozenset],
) -> float:
    """Realization fidelity, Section 8.4 of the manuscript.

    Average normalized gap between LP target and realized support, on
    non-sensitive itemsets in F_C.
    """
    S_set = set(S)
    nonsens = [X for X in F_C if X not in S_set]
    if not nonsens:
        return 100.0
    err = 0.0
    for X in nonsens:
        f = F_C[X]
        sp = support(X, D_realized)
        if f > 0:
            err += abs(sp - fprime.get(X, 0.0)) / f
    return (1 - err / len(nonsens)) * 100.0
