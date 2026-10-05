"""Script 03 - parameter sensitivity (reviewer R5 #4).

One-factor-at-a-time sweeps around a base setting, on one synthetic
configuration (|I|=50, |D|=500) and on Mushroom:
  * support threshold sigma
  * privacy margin eps
  * number of sensitive itemsets |S|
Reported: utility (LP and realized), privacy, fidelity, lost itemsets, runtime.
Output: results/sensitivity_raw.csv, results/sensitivity_summary.csv
"""
from __future__ import annotations

import time

import pandas as pd
from tqdm.auto import tqdm

from _common import Timer, parser, save, summarize
from apin import generate_synthetic_db, load_dataset, mine_frequent_itemsets, run_one_trial

SETTINGS = {
    "synthetic_n50_m500": dict(base_sigma=0.10, base_eps=0.01,
                               sigmas=[0.075, 0.10, 0.125, 0.15, 0.20],
                               epss=[0.005, 0.01, 0.02, 0.05],
                               n_sens=[1, 2, 5, 10]),
    "mushroom": dict(base_sigma=0.40, base_eps=0.01,
                     sigmas=[0.30, 0.35, 0.40, 0.45, 0.50],
                     epss=[0.005, 0.01, 0.02, 0.05],
                     n_sens=[1, 2, 5, 10]),
}
METRICS = ["n_F", "size_C", "Util_LP", "Util_R", "Util_R_all", "Priv", "Fid", "lost_pct",
           "t_e2e_safe", "t_e2e_full", "Speedup", "Speedup_E2E"]


def main() -> None:
    args = parser(__doc__, 20).parse_args()
    trials = 2 if args.quick else args.trials
    rows = []
    mushroom = None
    with Timer(f"Sensitivity: {trials} trials per point"):
        for setting, cfg in SETTINGS.items():
            if setting == "mushroom":
                mushroom = load_dataset("mushroom")
                if mushroom is None:
                    print("  !! mushroom not available, skipping")
                    continue
            grid = ([("sigma", s) for s in cfg["sigmas"]] + [("eps", e) for e in cfg["epss"]]
                    + [("n_sensitive", k) for k in cfg["n_sens"]])
            if args.quick:
                grid = grid[:2] + grid[5:6] + grid[9:10]
            cache = {}
            for factor, value in tqdm(grid, desc=setting):
                sigma = value if factor == "sigma" else cfg["base_sigma"]
                eps = value if factor == "eps" else cfg["base_eps"]
                n_s = value if factor == "n_sensitive" else None
                for t in range(trials):
                    if setting == "mushroom":
                        D = mushroom
                        if sigma not in cache:
                            t0 = time.perf_counter()
                            cache[sigma] = (mine_frequent_itemsets(D, sigma), time.perf_counter() - t0)
                        F_pre, t_mine = cache[sigma]
                    else:
                        D = generate_synthetic_db(50, 500, seed=50_000 + t)
                        F_pre, t_mine = None, None
                    r = run_one_trial(D, sigma, eps=eps, n_sensitive=n_s, random_state=4000 + t,
                                      F_pre=F_pre, t_mine_pre=t_mine, also_full_pipeline=True)
                    if r:
                        rows.append(dict(setting=setting, factor=factor, value=value, trial=t, **r))
    df = pd.DataFrame(rows)
    save(df, "sensitivity_raw.csv")
    save(summarize(df, ["setting", "factor", "value"], METRICS), "sensitivity_summary.csv")


if __name__ == "__main__":
    main()
