"""Script 02 — Real benchmark experiments (Tables 4 and 6).

Downloads FIMI datasets on first run, then runs 20 trials per dataset with
random sensitive-itemset selections. Reports both dataset properties (Table 4)
and per-dataset metrics with mean ± std-dev (Table 6).

Output: results/real_dataset_properties.csv, results/real_results.csv
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from apin import (
    DATASETS,
    DEFAULT_REAL,
    EXTENDED_REAL,
    download_dataset,
    load_fimi,
    run_one_trial,
)

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


CONFIG = dict(
    n_trials=20,
    datasets="default",  # "default" (4) or "extended" (6)
    full_lp_for_all=False,
    # Datasets to also include the full-space LP comparison for (slow on
    # very large |F|; "mushroom" is small enough to be fast).
    full_lp_for=("mushroom",),
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=CONFIG["n_trials"])
    ap.add_argument("--datasets", choices=["default", "extended"], default=CONFIG["datasets"])
    ap.add_argument("--full-lp-all", action="store_true",
                    help="Run full-space LP on every dataset (very slow on large datasets).")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    n_trials = args.trials
    pool = EXTENDED_REAL if args.datasets == "extended" else DEFAULT_REAL
    full_lp_for = (
        set(pool)
        if (args.full_lp_all or CONFIG["full_lp_for_all"])
        else set(CONFIG["full_lp_for"])
    )

    print(f"Real benchmarks: {n_trials} trials × {len(pool)} datasets")
    print(f"Datasets: {pool}")
    print(f"Full-space LP for: {sorted(full_lp_for)}")
    print()

    real_props: list[dict] = []
    real_rows: list[dict] = []

    for name in pool:
        path = download_dataset(name)
        if path is None:
            print(f"Skipping {name} -- no file.")
            continue
        sigma = DATASETS[name]["sigma"]
        print(f"=== {name} (σ={sigma}) ===")
        transactions = load_fimi(path)
        n_items_total = len(set().union(*transactions))
        print(f"  {len(transactions)} transactions, {n_items_total} distinct items.")

        do_full_lp = name in full_lp_for
        rows = []
        for trial in tqdm(range(n_trials), leave=False):
            r = run_one_trial(
                transactions,
                sigma=sigma,
                random_state=3000 + trial,
                measure_fid=True,
                also_full_lp=do_full_lp,
            )
            if r is not None:
                r["dataset"] = name
                rows.append(r)

        if not rows:
            print(f"  (no trials returned data)")
            print()
            continue

        df = pd.DataFrame(rows)
        real_props.append(dict(
            dataset=name,
            n_items=int(df["n_items"].iloc[0]),
            n_trans=int(df["n_trans"].iloc[0]),
            sigma=sigma,
            n_F=int(df["n_F"].mean()),
            rho=df["rho"].mean(),
            Q=df["Q"].mean(),
        ))
        agg_keys = ["DimRed", "Speedup", "Util_LP", "Priv", "Fid"]
        agg = {col: (df[col].mean(), df[col].std()) for col in agg_keys}
        real_rows.append(dict(
            dataset=name,
            **{f"{k}_mean": v[0] for k, v in agg.items()},
            **{f"{k}_std":  v[1] for k, v in agg.items()},
        ))
        spd = (
            f"{agg['Speedup'][0]:.2f}×±{agg['Speedup'][1]:.2f}"
            if not np.isnan(agg["Speedup"][0])
            else "skipped"
        )
        print(
            f"  DimRed={agg['DimRed'][0]:.1f}±{agg['DimRed'][1]:.1f}  "
            f"Speedup={spd}  "
            f"Util_LP={agg['Util_LP'][0]:.1f}  "
            f"Priv={agg['Priv'][0]:.1f}  "
            f"Fid={agg['Fid'][0]:.1f}"
        )
        print()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(real_props).to_csv(out_dir / "real_dataset_properties.csv", index=False)
    pd.DataFrame(real_rows).to_csv(out_dir / "real_results.csv", index=False)
    print(f"Wrote {out_dir / 'real_dataset_properties.csv'}")
    print(f"Wrote {out_dir / 'real_results.csv'}")


if __name__ == "__main__":
    main()
