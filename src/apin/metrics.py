"""Metrics: support, graph statistics, DimRed, utility, privacy, fidelity.

v1.1 adds the *realized* utility metric requested in the second review round:
  Util_R = (1 - mean_{X in F\\S} |supp_{D'}(X) - f(X)| / f(X)) x 100%
i.e. Eq. (24) evaluated on the sanitized database D' instead of the LP targets.
It is the metric directly comparable with baselines that output a database.

All support computations use a bitset index, so they are fast on large D.
"""
from __future__ import annotations

from typing import Iterable, Mapping, Sequence

import networkx as nx

from apin.algorithms import item_bitsets

try:
    import community as community_louvain  # type: ignore
    HAS_LOUVAIN = True
except ImportError:
    HAS_LOUVAIN = False


class SupportIndex:
    """Bitset index over a transaction list; ``supp(X)`` in O(|X|) big-int ANDs."""

    def __init__(self, D: Sequence[Iterable]):
        self.m = len(D)
        self._bits = item_bitsets(D)
        self._cache: dict = {}

    def count(self, X: frozenset) -> int:
        if X in self._cache:
            return self._cache[X]
        if len(X) == 0:
            c = self.m
        else:
            it = iter(X)
            b = self._bits.get(next(it), 0)
            for i in it:
                if not b:
                    break
                b &= self._bits.get(i, 0)
            c = b.bit_count()
        self._cache[X] = c
        return c

    def supp(self, X: frozenset) -> float:
        return self.count(X) / self.m if self.m else 0.0


def support(X: frozenset, D: Sequence[Iterable]) -> float:
    """Empirical support of itemset X in transaction list D."""
    if len(D) == 0:
        return 0.0
    return sum(1 for t in D if X.issubset(t)) / len(D)


def graph_density(G: nx.Graph) -> float:
    """rho = 2|E| / (n(n-1))."""
    n = G.number_of_nodes()
    if n < 2:
        return 0.0
    return 2 * G.number_of_edges() / (n * (n - 1))


def graph_modularity(G: nx.Graph) -> float:
    """Best-partition modularity Q via Louvain (on the non-isolated subgraph)."""
    if G.number_of_edges() == 0 or not HAS_LOUVAIN:
        return 0.0
    try:
        H = G.subgraph([v for v in G if G.degree(v) > 0])
        part = community_louvain.best_partition(H, random_state=0)
        return community_louvain.modularity(part, H)
    except Exception:
        return 0.0


def metric_dim_red(C: set, items: Sequence) -> float:
    """DimRed = (1 - |C|/n) x 100%."""
    return (1 - len(C) / len(items)) * 100.0


def _rel_err_utility(F: Mapping, S: Iterable, value_of) -> float:
    S_set = set(S)
    nonsens = [X for X in F if X not in S_set]
    if not nonsens:
        return 100.0
    err = 0.0
    for X in nonsens:
        f = F[X]
        if f > 0:
            err += abs(value_of(X) - f) / f
    return (1 - err / len(nonsens)) * 100.0


def metric_utility_lp(F_C: Mapping, fprime: Mapping, S: Iterable) -> float:
    """LP utility (Eq. 24 on LP targets f')."""
    return _rel_err_utility(F_C, S, lambda X: fprime.get(X, 0.0))


def metric_utility_realized(D_realized, F: Mapping, S: Iterable, index: SupportIndex | None = None) -> float:
    """Realized utility (Eq. 24 on supp_{D'}), over whatever family F is given."""
    idx = index or SupportIndex(D_realized)
    return _rel_err_utility(F, S, idx.supp)


def metric_privacy(D_realized, S: Iterable, sigma: float, index: SupportIndex | None = None) -> float:
    """Percentage of sensitive itemsets with realized support < sigma in D'."""
    S_list = list(S)
    if not S_list:
        return 100.0
    idx = index or SupportIndex(D_realized)
    return sum(1 for X in S_list if idx.supp(X) < sigma) / len(S_list) * 100.0


def metric_fidelity(D_realized, F_C: Mapping, fprime: Mapping, S: Iterable, index: SupportIndex | None = None) -> float:
    """Realization fidelity (Eq. 27): gap between supp_{D'} and LP targets."""
    idx = index or SupportIndex(D_realized)
    S_set = set(S)
    nonsens = [X for X in F_C if X not in S_set]
    if not nonsens:
        return 100.0
    err = 0.0
    for X in nonsens:
        f = F_C[X]
        if f > 0:
            err += abs(idx.supp(X) - fprime.get(X, 0.0)) / f
    return (1 - err / len(nonsens)) * 100.0


def metric_side_effects(D_realized, F: Mapping, S: Iterable, sigma: float, index: SupportIndex | None = None) -> dict:
    """Standard hiding side-effects: lost non-sensitive frequent itemsets
    (``misses cost``) as count and percentage of F \\ S."""
    idx = index or SupportIndex(D_realized)
    S_set = set(S)
    nonsens = [X for X in F if X not in S_set]
    lost = sum(1 for X in nonsens if idx.supp(X) < sigma)
    return dict(lost=lost, lost_pct=(100.0 * lost / len(nonsens)) if nonsens else 0.0)
