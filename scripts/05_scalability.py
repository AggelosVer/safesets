"""Script 05 - item scalability vs transaction scalability (reviewer R4 #5).

Two separate axes, each changing ONE dimension:
  items:        |D| = 2000 fixed; |I| in {50, 100, 200, 400}. Community size is
                kept at 25 items (n_communities = |I|/25) and sigma = 0.2 /
                n_communities, eps = 0.1 sigma, so every community has the same
                internal structure and only the number of communities grows.
  transactions: |I| = 100 fixed (4 communities, sigma = 0.05, eps = 0.01);
                |D| in {500, 1000, 2000, 5000, 10000, 20000}.
The no-safe-set pipeline is skipped (NaN) when |F| > 200000.
Output: results/scalability_raw.csv, results/scalability_summary.csv
"""
from __future__ import annotations

import pandas as pd
from tqdm.auto import tqdm

from _common import Timer, parser, save, summarize
from apin import generate_synthetic_db, run_one_trial

METRICS = ["n_F", "n_F_C", "size_C", "DimRed", "Util_R_all", "Priv", "Fid", "t_mine", "t_safe",
           "t_lp_safe", "t_realize", "t_e2e_safe", "t_lp_full", "t_realize_full", "t_e2e_full",
           "Speedup", "Speedup_E2E"]


def main() -> None:
    args = parser(__doc__, 10).parse_args()
    trials = 2 if args.quick else args.trials
    item_axis = [50, 100] if args.quick else [50, 100, 200, 400]
    trans_axis = [500, 2000] if args.quick else [500, 1000, 2000, 5000, 10000, 20000]
    points = ([("items", n, 2000, n // 25, 0.2 / (n // 25)) for n in item_axis]
              + [("transactions", 100, m, 4, 0.05) for m in trans_axis])
    rows = []
    with Timer(f"Scalability: {trials} trials x {len(points)} points"):
        for axis, n, m, nc, sigma in tqdm(points):
            eps = 0.1 * sigma if axis == "items" else 0.01
            for t in range(trials):
                D = generate_synthetic_db(n, m, n_communities=nc, seed=7000 + 17 * n + m + t)
                r = run_one_trial(D, sigma, eps=eps, random_state=8000 + t, also_full_pipeline=True)
                if r:
                    rows.append(dict(axis=axis, cfg_items=n, cfg_trans=m, n_communities=nc, trial=t, **r))
    df = pd.DataFrame(rows)
    save(df, "scalability_raw.csv")
    save(summarize(df, ["axis", "cfg_items", "cfg_trans", "sigma"], METRICS), "scalability_summary.csv")


if __name__ == "__main__":
    main()
