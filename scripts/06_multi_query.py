"""Script 06 - multi-query cost (reviewer R4 #3).

For r in {1, 2, 4, 8} analyst queries (each 2-3 random frequent items, on top
of the sensitive items), compare two strategies of Section 6.2:
  separate : one safe set, LP and realization PER query (r releases)
  union    : a single safe set for B_multi = union of all queries (1 release)
Reported: total and per-query recomputation time, safe-set sizes, realized
utility, and the fraction of non-sensitive frequent itemsets whose released
support differs across the r separate releases (cross-release inconsistency,
i.e. the surface for the reconstruction attack listed in Section 4.3).
Mining is done once and shared by both strategies.
Output: results/multi_query_raw.csv, results/multi_query_summary.csv
"""
from __future__ import annotations

import random

import pandas as pd
from tqdm.auto import tqdm

from _common import Timer, parser, save, summarize
from apin import (DATASETS, SupportIndex, generate_synthetic_db, load_dataset,
                  mine_frequent_itemsets, run_one_trial, sample_sensitive)


def main() -> None:
    args = parser(__doc__, 10).parse_args()
    trials = 2 if args.quick else args.trials
    rs = [1, 2] if args.quick else [1, 2, 4, 8]
    settings = [("synthetic_n100_m2000", None, 0.05), ("mushroom", "mushroom", DATASETS["mushroom"]["sigma"])]
    rows = []
    with Timer(f"Multi-query: {trials} trials x r in {rs}"):
        for setting, dname, sigma in settings:
            real = load_dataset(dname) if dname else None
            F_real = mine_frequent_itemsets(real, sigma) if real is not None else None
            for t in tqdm(range(trials), desc=setting):
                D = real if real is not None else generate_synthetic_db(100, 2000, seed=100_000 + t)
                F = F_real if real is not None else mine_frequent_itemsets(D, sigma)
                rng = random.Random(9000 + t)
                S = sample_sensitive(F, rng)
                singles = sorted({next(iter(X)) for X in F if len(X) == 1})
                queries = [set(rng.sample(singles, rng.randint(2, 3))) for _ in range(max(rs))]
                for r in rs:
                    Qs = queries[:r]
                    sep = [run_one_trial(D, sigma, sensitive_itemsets=S, F_pre=F, t_mine_pre=0.0,
                                         extra_query_items=q, also_full_lp=False,
                                         also_full_pipeline=False, return_artifacts=True) for q in Qs]
                    uni_row, _ = run_one_trial(D, sigma, sensitive_itemsets=S, F_pre=F, t_mine_pre=0.0,
                                               extra_query_items=set().union(*Qs), also_full_lp=False,
                                               also_full_pipeline=False, return_artifacts=True)
                    nonsens = [X for X in F if X not in S]
                    idxs = [SupportIndex(a["D_real"]) for _, a in sep]
                    incons = (100.0 * sum(1 for X in nonsens if len({ix.count(X) for ix in idxs}) > 1)
                              / len(nonsens)) if (r > 1 and nonsens) else 0.0
                    per_q = [row["t_graph"] + row["t_safe"] + row["t_lp_safe"] + row["t_realize"] for row, _ in sep]
                    rows.append(dict(
                        setting=setting, trial=t, r=r,
                        sep_total_s=sum(per_q), sep_per_query_s=sum(per_q) / r,
                        sep_mean_size_C=sum(row["size_C"] for row, _ in sep) / r,
                        sep_mean_Util_R_all=sum(row["Util_R_all"] for row, _ in sep) / r,
                        sep_inconsistent_pct=incons,
                        union_total_s=uni_row["t_graph"] + uni_row["t_safe"] + uni_row["t_lp_safe"] + uni_row["t_realize"],
                        union_size_C=uni_row["size_C"], union_Util_R_all=uni_row["Util_R_all"],
                        union_Priv=uni_row["Priv"], n_F=len(F), n_items=len(set().union(*D)),
                    ))
    df = pd.DataFrame(rows)
    save(df, "multi_query_raw.csv")
    cols = [c for c in df.columns if c.startswith(("sep_", "union_"))]
    save(summarize(df, ["setting", "r"], cols), "multi_query_summary.csv")


if __name__ == "__main__":
    main()
