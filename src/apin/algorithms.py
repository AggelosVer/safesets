"""Core algorithms: frequent itemset mining, dependency graph, safe set, LP,
realization.

v1.1 changes (second-round revision, APIN-D-26-00857):
  * ``mine_frequent_itemsets`` now uses an exact bitset (vertical) Eclat miner
    instead of mlxtend's Apriori. The output is identical (same itemsets, same
    supports) but it runs on sparse benchmarks such as Retail and T10I4D100K,
    where the dense one-hot encoding used by mlxtend exhausts memory.
  * ``realize`` is an algorithmically equivalent but much faster implementation
    of the greedy item-removal procedure (Algorithm 3). Removing an item of X
    from a transaction T makes T stop containing X, so the sequential greedy
    choice is equivalent to ranking all candidate transactions once by their
    best side-effect score. Tie-breaking is preserved (database order first,
    then item order).
"""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Mapping, Sequence

import numpy as np
import networkx as nx
import cvxpy as cp


# ---------------------------------------------------------------------------
# Bitset helpers (shared with metrics.py)
# ---------------------------------------------------------------------------

def item_bitsets(D: Sequence[Iterable], items: Iterable | None = None) -> dict:
    """Return ``{item: python-int bitset of transaction ids containing item}``."""
    m = len(D)
    tids: dict = defaultdict(list)
    for t, T in enumerate(D):
        for i in T:
            tids[i].append(t)
    keys = list(tids.keys()) if items is None else list(items)
    out = {}
    for i in keys:
        arr = np.zeros(m, dtype=bool)
        lst = tids.get(i, [])
        if lst:
            arr[lst] = True
        out[i] = int.from_bytes(np.packbits(arr, bitorder="little").tobytes(), "little")
    return out


# ---------------------------------------------------------------------------
# Phase 1: Frequent itemset mining (exact Eclat over bitsets)
# ---------------------------------------------------------------------------

def mine_frequent_itemsets(
    transactions: Sequence[Iterable], sigma: float, max_len: int | None = None
) -> dict[frozenset, float]:
    """Return ``{frozenset(itemset): support}`` for all itemsets with
    support >= ``sigma`` (support as a fraction of |D|). The empty itemset is
    excluded."""
    m = len(transactions)
    if m == 0:
        return {}
    min_count = sigma * m - 1e-9
    bs = item_bitsets(transactions)
    freq = sorted(
        ((i, b) for i, b in bs.items() if b.bit_count() >= min_count),
        key=lambda p: (str(type(p[0])), p[0]),
    )
    F: dict[frozenset, float] = {}

    def rec(prefix: tuple, prefix_bits: int | None, ext: list) -> None:
        for k, (i, b) in enumerate(ext):
            nb = b if prefix_bits is None else (prefix_bits & b)
            c = nb.bit_count()
            if c >= min_count:
                X = prefix + (i,)
                F[frozenset(X)] = c / m
                if max_len is None or len(X) < max_len:
                    rec(X, nb, ext[k + 1:])

    rec((), None, freq)
    return F


# ---------------------------------------------------------------------------
# Phase 2: Dependency graph G_F = (I, E), {i,j} in E iff {i,j} in F
# ---------------------------------------------------------------------------

def dependency_graph(F: Mapping[frozenset, float], items: Sequence) -> nx.Graph:
    """Build the dependency graph from frequent 2-itemsets."""
    G = nx.Graph()
    G.add_nodes_from(items)
    for X in F:
        if len(X) == 2:
            i, j = list(X)
            G.add_edge(i, j)
    return G


# ---------------------------------------------------------------------------
# Phase 4: Algorithm 2 -- iterative safe-set computation
# ---------------------------------------------------------------------------

def frontier(x, C: set, G: nx.Graph) -> frozenset:
    """N(x) ∩ C as a frozenset."""
    return frozenset(n for n in G.neighbors(x) if n in C)


def compute_safe_set(
    B: Iterable, F: Mapping[frozenset, float], G: nx.Graph, items: Sequence
) -> set:
    """Algorithm 2 of the manuscript (unchanged from v1.0).

    Items with no neighbour in the dependency graph can never violate the
    safety condition, so only nodes with degree > 0 are scanned.
    """
    C = set(B)
    F_keys = set(F.keys())
    candidates = [x for x in items if G.degree(x) > 0]
    while True:
        violations: list[tuple] = []
        for x in candidates:
            if x in C:
                continue
            front = frontier(x, C, G)
            if len(front) > 0 and front not in F_keys:
                violations.append((x, len(front)))
        if not violations:
            break
        violations.sort(key=lambda p: (-p[1], hash(p[0])))
        C.add(violations[0][0])
    return C


def restrict_to_safe_set(F: Mapping[frozenset, float], C: set) -> dict[frozenset, float]:
    """Return ``{X in F : X ⊆ C}``."""
    Cset = set(C)
    return {X: s for X, s in F.items() if X <= Cset}


# ---------------------------------------------------------------------------
# Phase 5: LP with deviation-minimizing objective (Section 7) -- unchanged
# ---------------------------------------------------------------------------

def solve_lp(
    F_C: Mapping[frozenset, float],
    S: Iterable[frozenset],
    sigma: float,
    eps: float,
    anchor_sensitive: bool = True,
) -> dict[frozenset, float]:
    """Continuous LP of Section 7.

    ``anchor_sensitive`` (new in v1.1, default True): the deviation of the
    sensitive itemsets from their original support is also minimized, so that
    f'(X) = sigma - eps at the optimum, as in the running example of Section
    7.3. In v1.0 the sensitive variables did not appear in the objective; any
    value in [0, sigma - eps] was then optimal and HiGHS returned f'(X) = 0,
    which made the realization step delete *every* occurrence of X. Pass
    ``anchor_sensitive=False`` to reproduce the v1.0 behaviour.
    """
    keys = list(F_C.keys())
    idx = {k: i for i, k in enumerate(keys)}
    n_var = len(keys)
    if n_var == 0:
        return {}

    fp = cp.Variable(n_var, nonneg=True)
    bounds = np.array([F_C[k] for k in keys])
    constraints = [fp <= bounds]

    S_set = set(S)
    for X in S_set:
        if X in idx:
            constraints.append(fp[idx[X]] <= sigma - eps)

    by_size: dict[int, list] = defaultdict(list)
    for k in keys:
        by_size[len(k)].append(k)
    rows_hi, rows_lo = [], []
    for sz in sorted(by_size):
        if sz < 2:
            continue
        for X in by_size[sz]:
            for i_drop in X:
                Y = X - {i_drop}
                if Y in idx:
                    rows_hi.append(idx[X])
                    rows_lo.append(idx[Y])
    if rows_hi:
        constraints.append(fp[rows_hi] <= fp[rows_lo])

    sens_mask = np.array([1.0 if k in S_set else 0.0 for k in keys])
    nonsens_mask = 1.0 - sens_mask
    d = cp.Variable(n_var, nonneg=True)
    constraints.append(fp - bounds <= d)
    constraints.append(bounds - fp <= d)
    if anchor_sensitive:
        # Sensitive variables are bounded above by min(f, sigma-eps), so
        # minimizing (f - f') pushes them up to sigma - eps.
        objective = cp.Minimize(cp.sum(cp.multiply(nonsens_mask, d))
                                + cp.sum(cp.multiply(sens_mask, bounds - fp)))
    else:
        objective = cp.Minimize(cp.sum(cp.multiply(nonsens_mask, d)))

    prob = cp.Problem(objective, constraints)
    try:
        prob.solve(solver=cp.HIGHS)
    except Exception:
        prob.solve()

    if fp.value is None:
        return {k: 0.0 for k in keys}
    fp_val = np.array(fp.value).flatten()
    return {keys[i]: float(max(0.0, fp_val[i])) for i in range(n_var)}


# ---------------------------------------------------------------------------
# Phase 6: Algorithm 3 -- greedy item-removal realization
# ---------------------------------------------------------------------------

def realize(
    D: Sequence[Iterable],
    F_C: Mapping[frozenset, float],
    fprime: Mapping[frozenset, float],
    S: Iterable[frozenset],
    sigma: float,
    eps: float,
) -> list[set]:
    """Algorithm 3 of the manuscript (greedy item removal).

    For each sensitive X (decreasing original support), remove one item of X
    from the transactions containing X until at most floor(f'(X)·m) of them
    remain. The (T, i) pair chosen at each step minimizes the side-effect score
    = number of non-sensitive itemsets Y in F_C with i ∈ Y ⊆ T.

    Equivalent to the v1.0 implementation: once an item of X is removed from
    T, T no longer contains X and leaves the candidate pool, and the scores of
    other transactions are unaffected. The sequential greedy therefore equals
    selecting the ``excess`` candidates with the smallest best-score (ties
    broken by database order, then by item order).
    """
    Dp = [set(t) for t in D]
    m = len(Dp)
    if m == 0:
        return Dp

    S_list = list(S)
    S_set = set(S_list)
    nonsens = [Y for Y in F_C if Y not in S_set]
    S_sorted = sorted(S_list, key=lambda X: -F_C.get(X, 0.0))

    for X in S_sorted:
        target_count = int(np.floor(fprime.get(X, 0.0) * m + 1e-9))
        idx = [k for k, T in enumerate(Dp) if X <= T]
        excess = len(idx) - target_count
        if excess <= 0:
            continue
        relevant = [Y for Y in nonsens if Y & X]
        cand = []
        for order, k in enumerate(idx):
            T = Dp[k]
            counts = dict.fromkeys(X, 0)
            for Y in relevant:
                if Y <= T:
                    for i in Y & X:
                        counts[i] += 1
            best_i, best_s = None, None
            for i in list(X & T):
                s = counts[i]
                if best_i is None or s < best_s:
                    best_i, best_s = i, s
            cand.append((best_s, order, k, best_i))
        cand.sort(key=lambda c: (c[0], c[1]))
        for _, _, k, i in cand[:excess]:
            Dp[k].discard(i)

    return Dp
