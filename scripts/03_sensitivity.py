"""Script 03 — Sensitivity to σ and ε on a representative dataset (Figure 2).

Sweeps σ × ε grid and reports DimRed, Speedup, Util_LP, Fid for each cell.
Saves figure as PDF and PNG and the underlying CSV.

Output: results/sensitivity_results.csv, results/sensitivity.{pdf,png}
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from apin import DATASETS, download_dataset, load_fimi, run_one_trial

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


CONFIG = dict(
    dataset="retail",
    sigmas=(0.005, 0.01, 0.02, 0.05, 0.10),
    epsilons=(0.001, 0.005, 0.01, 0.05, 0.10),
    n_trials=3,
    out_dir="results",
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=CONFIG["dataset"])
    ap.add_argument("--trials", type=int, default=CONFIG["n_trials"])
    ap.add_argument("--out-dir", default=CONFIG["out_dir"])
    args = ap.parse_args()

    sigmas = list(CONFIG["sigmas"])
    epsilons = list(CONFIG["epsilons"])
    print(f"Sensitivity sweep on {args.dataset}: σ × ε = {len(sigmas)} × {len(epsilons)} cells, "
          f"{args.trials} trials each.")
    print()

    path = download_dataset(args.dataset)
    if path is None:
        print(f"Could not get dataset {args.dataset}; aborting.")
        return
    transactions = load_fimi(path)
    n_items = len(set().union(*transactions))
    print(f"{args.dataset}: {len(transactions)} transactions, {n_items} items.")

    rows = []
    total_cells = sum(1 for s in sigmas for e in epsilons if e <= s)
    pbar = tqdm(total=total_cells * args.trials, desc="grid")
    for sigma in sigmas:
        for eps in epsilons:
            if eps > sigma:
                continue
            trial_rows = []
            for trial in range(args.trials):
                r = run_one_trial(
                    transactions,
                    sigma=sigma,
                    eps=eps,
                    random_state=5000 + trial,
                    measure_fid=True,
                    also_full_lp=False,
                )
                pbar.update(1)
                if r is not None:
                    trial_rows.append(r)
            if not trial_rows:
                continue
            df = pd.DataFrame(trial_rows)
            rows.append(dict(
                sigma=sigma,
                eps=eps,
                DimRed=df["DimRed"].mean(),
                Util_LP=df["Util_LP"].mean(),
                Fid=df["Fid"].mean(),
                t_lp_safe=df["t_lp_safe"].mean(),
            ))
    pbar.close()

    if not rows:
        print("No data produced; aborting.")
        return

    sens_df = pd.DataFrame(rows)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sens_df.to_csv(out_dir / "sensitivity_results.csv", index=False)
    print(f"Wrote {out_dir / 'sensitivity_results.csv'}")

    # 2x2 panel
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, metric, title in zip(
        axes.flat,
        ["DimRed", "t_lp_safe", "Util_LP", "Fid"],
        [
            "Dimension reduction (%)",
            "LP solving time (s)",
            "LP utility (%)",
            "Realization fidelity (%)",
        ],
    ):
        pivot = sens_df.pivot(index="eps", columns="sigma", values=metric)
        im = ax.imshow(pivot.values, aspect="auto", origin="lower", cmap="viridis")
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([f"{s:g}" for s in pivot.columns])
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels([f"{e:g}" for e in pivot.index])
        ax.set_xlabel(r"$\sigma$")
        ax.set_ylabel(r"$\varepsilon$")
        ax.set_title(title)
        plt.colorbar(im, ax=ax)
    fig.suptitle(rf"Sensitivity to $\sigma$ and $\varepsilon$ on {args.dataset}", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_dir / "sensitivity.png", dpi=150, bbox_inches="tight")
    fig.savefig(out_dir / "sensitivity.pdf", bbox_inches="tight")
    print(f"Wrote {out_dir / 'sensitivity.pdf'} and .png")


if __name__ == "__main__":
    main()
