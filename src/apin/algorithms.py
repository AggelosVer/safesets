"""Core algorithms: Apriori wrapper, dependency graph, safe set, LP, Realize.

Each function corresponds to a section of the revised manuscript. The naming
mirrors Algorithms 1-3 in the paper.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import networkx as nx
import cvxpy as cp
from mlxtend.frequent_patterns import apriori
from mlxtend.preprocessing import TransactionEncoder


# ---------------------------------------------------------------------------
# Phase 1: Frequent itemset mining (delegates to mlxtend's Apriori)
# ---------------------------------------------------------------------------

def mine_frequent_itemsets(
    transactions: Sequence[Iterable], sigma: float
) -> dict[frozenset, float]:
    """Return ``{frozenset(itemset): support_in_[0,1]}`` for itemsets with
    support >= ``sigma``.

    Parameters
    ----------
    transactions : sequence of iterables
        Each item is a transaction (list/set of hashable items).
    sigma : float
        Minimum support threshold in (0, 1].

    Notes
    -----
    The empty itemset is filtered out (its support is 1.0 by definition but it
    is not used in the LP).
    """
    te = TransactionEncoder()
    arr = te.fit(transactions).transform(transactions)
    df = pd.DataFrame(arr, columns=te.columns_)
    fi = apriori(df, min_support=sigma, use_colnames=True, low_memory=False)
    return {
        frozenset(s): float(supp)
        for s, supp in zip(fi["itemsets"], fi["support"])
        if len(s) > 0
    }


# ---------------------------------------------------------------------------
# Phase 2: Dependency graph G_F = (I, E) where {i,j} in E iff {i,j} in F
# ---------------------------------------------------------------------------

def dependency_graph(
    F: Mapping[frozenset, float], items: Sequence
) -> nx.Graph:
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
    """Algorithm 2 of the manuscript.

    Iteratively expand C starting from B, adding the item with maximum rank
    (= |frontier|) among violators (items whose frontier is non-empty and
    not in F). Returns the safe set C.
    """
    C = set(B)
    F_keys = set(F.keys())
    while True:
        violations: list[tuple] = []
        for x in items:
            if x in C:
                continue
            front = frontier(x, C, G)
            if len(front) > 0 and front not in F_keys:
                violations.append((x, len(front)))
        if not violations:
            break
        # max rank, stable tiebreak via hash
        violations.sort(key=lambda p: (-p[1], hash(p[0])))
        C.add(violations[0][0])
    return C


def restrict_to_safe_set(
    F: Mapping[frozenset, float], C: set
) -> dict[frozenset, float]:
    """Return ``{X in F : X ⊆ C}``."""
    Cset = set(C)
    return {X: s for X, s in F.items() if set(X).issubset(Cset)}


# ---------------------------------------------------------------------------
# Phase 5: LP with deviation-minimizing objective (Section 7)
# ---------------------------------------------------------------------------

def solve_lp(
    F_C: Mapping[frozenset, float],
    S: Iterable[frozenset],
    sigma: float,
    eps: float,
) -> dict[frozenset, float]:
    """Build and solve the continuous LP from Section 7.

    Variables:    f'(X) for each X in F_C, continuous in [0, f(X)]
    Privacy:      f'(X) <= sigma - eps  for X in S ∩ F_C
    Antimonotonicity: for each immediate-superset pair Y ⊊ X, f'(X) <= f'(Y)
    Objective (deviation-minimizing):
                  minimize sum_{X non-sensitive} |f'(X) - f(X)|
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

    # Antimonotonicity through immediate supersets only (transitivity is implied)
    by_size: dict[int, list] = defaultdict(list)
    for k in keys:
        by_size[len(k)].append(k)
    for sz in sorted(by_size):
        if sz < 2:
            continue
        for X in by_size[sz]:
            for i_drop in X:
                Y = frozenset(X) - {i_drop}
                if Y in idx:
                    constraints.append(fp[idx[X]] <= fp[idx[Y]])

    sens_mask = np.array([1.0 if k in S_set else 0.0 for k in keys])
    nonsens_mask = 1.0 - sens_mask
    d = cp.Variable(n_var, nonneg=True)
    constraints.append(fp - bounds <= d)
    constraints.append(bounds - fp <= d)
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
# Phase 6: Algorithm 3 -- greedy item-removal realization (Section 8)
# ---------------------------------------------------------------------------

def realize(
    D: Sequence[Iterable],
    F_C: Mapping[frozenset, float],
    fprime: Mapping[frozenset, float],
    S: Iterable[frozenset],
    sigma: float,
    eps: float,
) -> list[set]:
    """Algorithm 3 of the manuscript.

    Greedy item removal driven by the LP target frequencies. For each
    sensitive itemset X (processed in decreasing order of original support),
    remove items from transactions containing X until the realized support
    falls at or below |fprime(X) * m| transactions. The (T, item) pair
    chosen at each step minimizes the side-effect score (the count of
    non-sensitive itemsets in F_C that contain the item and are subsets of T).

    Returns the sanitized transaction list as a list of sets.
    """
    Dp = [set(t) for t in D]
    m = len(Dp)
    if m == 0:
        return Dp

    S_list = list(S)
    F_C_keys = list(F_C.keys())
    nonsens = [Y for Y in F_C_keys if Y not in set(S_list)]

    # Process sensitive itemsets in decreasing original support
    S_sorted = sorted(S_list, key=lambda X: -F_C.get(X, 0.0))

    for X in S_sorted:
        target_count = int(np.floor(fprime.get(X, 0.0) * m))
        contain_X = [t for t in Dp if X.issubset(t)]
        while len(contain_X) > target_count:
            # Choose (T, i) minimizing side-effect score
            best: tuple | None = None
            best_score: int | None = None
            for T in contain_X:
                # Iterate over a list copy because we may mutate later
                for i in list(X & T):
                    score = sum(1 for Y in nonsens if i in Y and Y.issubset(T))
                    if best is None or score < best_score:
                        best = (T, i)
                        best_score = score
            if best is None:
                break
            T_star, i_star = best
            T_star.discard(i_star)
            contain_X = [t for t in Dp if X.issubset(t)]

    return Dp
