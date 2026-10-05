"""Script 01 - synthetic experiments (Table 4 of the manuscript).

Same six configurations as the first revision, 20 trials each, now with
realized utility, end-to-end timing with and without safe sets, and LP-stage
plus end-to-end speedups.
Output: results/synthetic_raw.csv (one row per trial),
        results/synthetic_summary.csv (mean/std/median/IQR per configuration)
"""
from __future__ import annotations

import pandas as pd
from tqdm.auto import tqdm

from _common import Timer, parser, save, summarize
from apin import SYNTHETIC_CONFIGS, generate_synthetic_db, run_one_trial

METRICS = ["n_F", "n_F_C", "rho", "Q", "size_C", "DimRed", "Util_LP", "Util_R", "Util_R_all",
           "Util_R_full", "Priv", "Fid", "lost_pct", "Speedup", "Speedup_E2E", "t_mine", "t_graph",
           "t_safe", "t_lp_safe", "t_realize", "t_e2e_safe", "t_lp_full", "t_realize_full", "t_e2e_full"]


def main() -> None:
    args = parser(__doc__, 20).parse_args()
    trials = 2 if args.quick else args.trials
    configs = SYNTHETIC_CONFIGS[:4] if args.quick else SYNTHETIC_CONFIGS
    rows = []
    with Timer(f"Synthetic: {trials} trials x {len(configs)} configs"):
        for cfg in configs:
            for t in tqdm(range(trials), desc=cfg["name"], leave=False):
                D = generate_synthetic_db(cfg["n_items"], cfg["m_trans"], seed=1000 * cfg["n_items"] + t)
                r = run_one_trial(D, cfg["sigma"], random_state=2000 + t, also_full_pipeline=True)
                if r:
                    rows.append(dict(config=cfg["name"], cfg_items=cfg["n_items"], cfg_trans=cfg["m_trans"], trial=t, **r))
    df = pd.DataFrame(rows)
    save(df, "synthetic_raw.csv")
    save(summarize(df, ["config", "cfg_items", "cfg_trans", "sigma"], METRICS), "synthetic_summary.csv")


if __name__ == "__main__":
    main()
