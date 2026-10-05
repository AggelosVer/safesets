"""Script 04 - baseline comparison under the SAME protocol (reviewers R3, R5 #2).

Every method runs on the same databases, with the same sensitive itemsets, for
the same 20 trials. Utility is the REALIZED utility on the sanitized database
(Eq. 24 with supp_{D'}), which is the only quantity comparable across methods.

Methods:
  naive_deletion        random deletion of supporting transactions
  random_perturbation   random removal of items of X from supporting T
  greedy_border         greedy side-effect-minimizing removal, no LP, no safe set
  lp_no_safe_set        our LP + realization with C = I (ablation)
  ours                  LP + realization on the safe set (v1.1 objective)
  ours_v10_objective    as ours, with the v1.0 LP objective (sensitive terms
                        not anchored) -- reported for transparency
Times exclude the frequent-itemset mining step, which is shared.
Output: results/baselines_raw.csv, results/baselines_summary.csv
"""
from __future__ import annotations

import random
import time

import pandas as pd
from tqdm.auto import tqdm

from _common import Timer, parser, save, summarize
from apin import (DATASETS, baseline_greedy_border, baseline_lp_no_safe_set,
                  baseline_random_perturbation, baseline_random_transaction_deletion,
                  compute_safe_set, default_eps, dependency_graph, evaluate_method_metrics,
                  generate_synthetic_db, load_dataset, mine_frequent_itemsets, realize,
                  restrict_to_safe_set, sample_sensitive, solve_lp)


def ours(D, F, G, items, S, sigma, eps, anchor=True):
    C = compute_safe_set(set().union(*S), F, G, items)
    F_C = restrict_to_safe_set(F, C)
    S_C = {X for X in S if X <= C}
    return realize(D, F_C, solve_lp(F_C, S_C, sigma, eps, anchor), S_C, sigma, eps)


def main() -> None:
    args = parser(__doc__, 20).parse_args()
    trials = 2 if args.quick else args.trials
    settings = [("synthetic_n100_m2000", None, 0.05)] + [(n, n, DATASETS[n]["sigma"]) for n in
                                                          ["mushroom", "chess", "retail", "T10I4D100K"]]
    if args.quick:
        settings = [("synthetic_n50_m500", None, 0.10), ("mushroom", "mushroom", 0.40)]
    rows = []
    with Timer(f"Baselines: {trials} trials x {len(settings)} settings"):
        for setting, dname, sigma in settings:
            eps = default_eps(sigma)
            real = load_dataset(dname) if dname else None
            if dname and real is None:
                print(f"  !! skipping {dname}")
                continue
            F_real = mine_frequent_itemsets(real, sigma) if real is not None else None
            for t in tqdm(range(trials), desc=setting):
                if real is None:
                    n, m = (50, 500) if "n50" in setting else (100, 2000)
                    D = generate_synthetic_db(n, m, seed=1000 * n + t)
                    F = mine_frequent_itemsets(D, sigma)
                else:
                    D, F = real, F_real
                items = sorted(set().union(*D))
                G = dependency_graph(F, items)
                S = sample_sensitive(F, random.Random(5000 + t))
                methods = {
                    "naive_deletion": lambda: baseline_random_transaction_deletion(D, S, sigma, seed=t),
                    "random_perturbation": lambda: baseline_random_perturbation(D, S, sigma, eps, seed=t),
                    "greedy_border": lambda: baseline_greedy_border(D, F, S, sigma, eps),
                    "lp_no_safe_set": lambda: baseline_lp_no_safe_set(D, F, S, sigma, eps),
                    "ours": lambda: ours(D, F, G, items, S, sigma, eps, True),
                    "ours_v10_objective": lambda: ours(D, F, G, items, S, sigma, eps, False),
                }
                for mname, fn in methods.items():
                    t0 = time.perf_counter()
                    Dp = fn()
                    dt = time.perf_counter() - t0
                    rows.append(dict(setting=setting, method=mname, trial=t, sigma=sigma, eps=eps,
                                     n_F=len(F), n_sensitive=len(S), time_s=dt,
                                     **evaluate_method_metrics(Dp, F, S, sigma)))
    df = pd.DataFrame(rows)
    save(df, "baselines_raw.csv")
    save(summarize(df, ["setting", "method"], ["Priv", "Util_realized", "lost_pct", "time_s"]),
         "baselines_summary.csv")


if __name__ == "__main__":
    main()
