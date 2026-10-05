"""Script 02 - real benchmark experiments (reviewers R3 #1, R5 #1).

Mushroom, Chess, Retail and T10I4D100K (plus Accidents with --extended).
Frequent itemsets are mined once per dataset (mining time recorded) and each of
the 20 trials draws a different random set of 2-5 sensitive itemsets.
Output: results/real_properties.csv, results/real_raw.csv, results/real_summary.csv
"""
from __future__ import annotations

import time

import pandas as pd
from tqdm.auto import tqdm

from _common import Timer, parser, save, summarize
from apin import (DATASETS, DEFAULT_REAL, EXTENDED_REAL, dependency_graph, graph_density,
                  graph_modularity, load_dataset, mine_frequent_itemsets, run_one_trial)

METRICS = ["size_C", "DimRed", "n_F_C", "Util_LP", "Util_R", "Util_R_all", "Util_R_full", "Priv",
           "Fid", "lost_pct", "Speedup", "Speedup_E2E", "t_graph", "t_safe", "t_lp_safe",
           "t_realize", "t_e2e_safe", "t_lp_full", "t_realize_full", "t_e2e_full"]


def main() -> None:
    ap = parser(__doc__, 20)
    ap.add_argument("--extended", action="store_true", help="also run Accidents (340k transactions)")
    args = ap.parse_args()
    trials = 2 if args.quick else args.trials
    names = (["mushroom", "chess"] if args.quick else (EXTENDED_REAL if args.extended else DEFAULT_REAL))
    props, rows = [], []
    with Timer(f"Real benchmarks: {trials} trials x {names}"):
        for name in names:
            D = load_dataset(name)
            if D is None:
                print(f"  !! skipping {name}: data not available")
                continue
            sigma = DATASETS[name]["sigma"]
            t0 = time.perf_counter()
            F = mine_frequent_itemsets(D, sigma)
            t_mine = time.perf_counter() - t0
            items = sorted(set().union(*D))
            G = dependency_graph(F, items)
            props.append(dict(dataset=name, n_trans=len(D), n_items=len(items),
                              avg_len=sum(map(len, D)) / len(D), sigma=sigma, n_F=len(F),
                              n_F_ge2=sum(len(X) >= 2 for X in F), rho=graph_density(G),
                              Q=graph_modularity(G), t_mine=t_mine))
            print(f"  {name}: |D|={len(D)} |I|={len(items)} sigma={sigma} |F|={len(F)} mine={t_mine:.2f}s")
            for t in tqdm(range(trials), desc=name, leave=False):
                r = run_one_trial(D, sigma, random_state=3000 + t, F_pre=F, t_mine_pre=t_mine,
                                  also_full_pipeline=True)
                if r:
                    rows.append(dict(dataset=name, trial=t, **r))
    save(pd.DataFrame(props), "real_properties.csv")
    df = pd.DataFrame(rows)
    save(df, "real_raw.csv")
    save(summarize(df, ["dataset", "sigma", "eps"], METRICS), "real_summary.csv")


if __name__ == "__main__":
    main()
