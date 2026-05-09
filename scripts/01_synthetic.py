"""Script 01 — Synthetic experiments (Table 5 of the manuscript).

Runs 20 trials per synthetic configuration with random sensitive-itemset
selections. Reports mean ± std-dev of all metrics. Also computes the
dependency-graph density ρ and modularity Q per config.

Output: results/synthetic_results.csv
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from apin import SYNTHETIC_CONFIGS, generate_synthetic_db, run_one_trial

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


CONFIG = dict(
    n_trials=20,           # trials per synthetic config
    full_lp_for_all=False, # full-space LP only for the largest configs
    full_lp_configs=("syn_n50_m500", "syn_n75_m1000", "syn_n100_m2000"),
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=CONFIG["n_trials"])
    ap.add_argument("--full-lp-all", action="store_true",
                    help="Run full-space LP on every config (slower).")
    ap.add_argument("--out", default="results/synthetic_results.csv")
    args = ap.parse_args()

    n_trials = args.trials
    full_lp_for = (
        {c["name"] for c in SYNTHETIC_CONFIGS}
        if (args.full_lp_all or CONFIG["full_lp_for_all"])
        else set(CONFIG["full_lp_configs"])
    )

    print(f"Synthetic experiments: {n_trials} trials × {len(SYNTHETIC_CONFIGS)} configs")
    print(f"Full-space LP for: {sorted(full_lp_for)}")
    print()

    rows_out = []
    for cfg in SYNTHETIC_CONFIGS:
        print(f"=== {cfg['name']} (n={cfg['n_items']}, m={cfg['m_trans']}, σ={cfg['sigma']}) ===")
        do_full_lp = cfg["name"] in full_lp_for
        rows = []
        for trial in tqdm(range(n_trials), leave=False):
            transactions = generate_synthetic_db(
                n_items=cfg["n_items"],
                m_trans=cfg["m_trans"],
                seed=1000 * cfg["n_items"] + trial,
            )
            r = run_one_trial(
                transactions,
                sigma=cfg["sigma"],
                random_state=2000 + trial,
                measure_fid=True,
                also_full_lp=do_full_lp,
            )
            if r is not None:
                r["config"] = cfg["name"]
                rows.append(r)

        if not rows:
            print(f"  (no trials returned data)")
            continue

        df = pd.DataFrame(rows)
        agg_keys = ["size_C", "rho", "Q", "DimRed", "Speedup", "Util_LP", "Priv", "Fid"]
        agg = {col: (df[col].mean(), df[col].std()) for col in agg_keys}
        rows_out.append(dict(
            config=cfg["name"],
            n_items=cfg["n_items"],
            n_trans=cfg["m_trans"],
            n_F_mean=df["n_F"].mean(),
            **{f"{k}_mean": v[0] for k, v in agg.items()},
            **{f"{k}_std":  v[1] for k, v in agg.items()},
        ))
        spd = (
            f"{agg['Speedup'][0]:.2f}×"
            if not np.isnan(agg["Speedup"][0])
            else "skipped"
        )
        print(
            f"  ρ={agg['rho'][0]:.3f}  Q={agg['Q'][0]:.3f}  "
            f"|C|={agg['size_C'][0]:.1f}±{agg['size_C'][1]:.1f}  "
            f"DimRed={agg['DimRed'][0]:.1f}±{agg['DimRed'][1]:.1f}  "
            f"Speedup={spd}  "
            f"Util_LP={agg['Util_LP'][0]:.1f}  "
            f"Priv={agg['Priv'][0]:.1f}  "
            f"Fid={agg['Fid'][0]:.1f}"
        )
        print()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame(rows_out)
    out_df.to_csv(out, index=False)
    print(f"Wrote {out} with {len(out_df)} rows.")


if __name__ == "__main__":
    main()
