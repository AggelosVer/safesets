"""Inference attack for reviewer R4, comment 2.

Threat: an adversary receives the sanitized database D' and tries to recover
the ORIGINAL support f(X) of a hidden itemset X, in particular whether f(X) >=
sigma, using the supports of the (non-sensitive, released) subsets of X.

We use the complete set of deduction rules of Calders & Goethals ("Mining all
non-derivable frequent itemsets", PKDD 2002): for every J ⊊ X,

    delta_J(X) = sum_{J ⊆ I ⊊ X} (-1)^{|X \\ I| + 1} supp(I)

is an upper bound on supp(X) if |X \\ J| is odd and a lower bound if even.
The interval [L, U] is the tightest interval derivable from subset supports.

Evaluated per sensitive itemset:
  L_rel, U_rel : bounds computed from D' (what the adversary actually has)
  L_orig,U_orig: bounds computed from the original D (reference)
  proven       : L_rel >= sigma  -> adversary can PROVE X was frequent
  possible     : U_rel >= sigma  -> released statistics are consistent with
                                    X having been frequent
  err_released : |supp_D'(X) - f(X)|   (naive estimator: read D')
  err_mid      : |(L_rel + U_rel)/2 - f(X)|
  err_upper    : |U_rel - f(X)|
Plus a threshold-signature check: how many itemsets of D' fall in the band
[sigma - 2 eps, sigma) and what fraction of them are sensitive.
"""
from __future__ import annotations

from itertools import combinations

from apin.metrics import SupportIndex


def _proper_subsets(X: frozenset):
    items = sorted(X, key=str)
    for k in range(len(items)):
        for c in combinations(items, k):
            yield frozenset(c)


def ndi_bounds(X: frozenset, supp) -> tuple[float, float]:
    """Tightest [L, U] on supp(X) derivable from supports of proper subsets."""
    L, U = 0.0, 1.0
    subs = list(_proper_subsets(X))
    for J in subs:
        val = 0.0
        for I in subs:
            if J <= I:
                val += (-1) ** (len(X - I) + 1) * supp(I)
        if len(X - J) % 2 == 1:
            U = min(U, val)
        else:
            L = max(L, val)
    return max(0.0, L), min(1.0, U)


def attack_one(D_orig, D_real, S, sigma: float, eps: float,
               idx_orig: SupportIndex | None = None, idx_real: SupportIndex | None = None) -> list[dict]:
    io = idx_orig or SupportIndex(D_orig)
    ir = idx_real or SupportIndex(D_real)
    rows = []
    for X in S:
        f = io.supp(X)
        s_rel = ir.supp(X)
        L, U = ndi_bounds(X, ir.supp)
        Lo, Uo = ndi_bounds(X, io.supp)
        rows.append(dict(
            size=len(X), f_orig=f, supp_released=s_rel,
            L_rel=L, U_rel=U, L_orig=Lo, U_orig=Uo,
            proven=int(L >= sigma), possible=int(U >= sigma),
            proven_orig=int(Lo >= sigma),
            err_released=abs(s_rel - f), err_mid=abs((L + U) / 2 - f), err_upper=abs(U - f),
            width_rel=U - L, width_orig=Uo - Lo,
            in_band=int(sigma - 2 * eps <= s_rel < sigma),
        ))
    return rows
