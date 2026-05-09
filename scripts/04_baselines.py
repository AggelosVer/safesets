"""Script 04 — Baseline comparison (Table 7).

Compares Ours (LP + safe sets + Realize) against three baselines on the same
trials and same sensitive-itemset draws. Reports paired Wilcoxon signed-rank
tests on per-trial Util_realized differences.

Output: results/baseline_results.csv, results/baseline_summary.csv
"""
from __future__ import annotations

import argparse
import random
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as st
from tqdm.auto import tqdm

from apin import (
    DATASETS,
    DEFAULT_REAL,
    baseline_border_no_safe,
    baseline_random_perturbation,
    baseline_random_transaction_deletion,
    compute_safe_set,
    dependency_graph,
    download_dataset,
    evaluate_method_metrics,
    load_fimi,
    mine_frequent_itemsets,
    realize,
    restrict_to_safe_set,
    solve_lp,
)

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


CONFIG = dict(
    dataset="retail",
    n_trials=10,
    eps=0.01,
    out_dir="results",
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=CONFIG["dataset"])
    ap.add_argument("--trials", type=int, default=CONFIG["n_trials"])
    ap.add_argument("--eps", type=float, default=CONFIG["eps"])
    ap.add_argument("--out-dir", default=CONFIG["out_dir"])
    args = ap.parse_args()

    if args.dataset not in DATASETS:
        raise SystemExit(f"Unknown dataset: {args.dataset}. Available: {list(DATASETS)}")

    sigma = DATASETS[args.dataset]["sigma"]
    eps = args.eps

    print(f"Baselines on {args.dataset} (σ={sigma}, ε={eps}), {args.trials} trials")
    path = download_dataset(args.dataset)
    if path is None:
        raise SystemExit(f"Could not download {args.dataset}.")
    transactions = load_fimi(path)
    items = sorted(set().union(*transactions))

    print("Mining frequent itemsets (used by all baselines)...")
    F_full = mine_frequent_itemsets(transactions, sigma)
    if not F_full:
        raise SystemExit("No frequent itemsets at this sigma; aborting.")
    G = dependency_graph(F_full, items)
    print(f"  |F| = {len(F_full)},  |I| = {len(items)}")
    print()

    base_records: list[dict] = []
    for trial in tqdm(range(args.trials), desc="trials"):
        rng = random.Random(7000 + trial)
        candidates = [X for X in F_full if 2 <= len(X) <= 4]
        if not candidates:
            continue
        upper = min(5, len(candidates))
        lower = min(2, upper)
        n_sens = rng.randint(lower, upper)
        S_trial = set(rng.sample(candidates, n_sens))
        B = set().union(*S_trial)

        # Method 1: Ours (LP + safe sets + realize)
        t0 = time.perf_counter()
        C = compute_safe_set(B, F_full, G, items)
        F_C = restrict_to_safe_set(F_full, C)
        S_C = {X for X in S_trial if set(X).issubset(C)}
        fprime = solve_lp(F_C, S_C, sigma, eps)
        D_ours = realize(transactions, F_C, fprime, S_C, sigma, eps)
        t_ours = time.perf_counter() - t0

        # Baseline 1: random transaction deletion
        t0 = time.perf_counter()
        D_b1 = baseline_random_transaction_deletion(transactions, S_trial, sigma)
        t_b1 = time.perf_counter() - t0

        # Baseline 2: random item perturbation
        t0 = time.perf_counter()
        D_b2 = baseline_random_perturbation(transactions, S_trial, sigma)
        t_b2 = time.perf_counter() - t0

        # Baseline 3: same LP+Realize but with C = I (no safe sets)
        t0 = time.perf_counter()
        D_b3 = baseline_border_no_safe(transactions, F_full, S_trial, sigma, eps)
        t_b3 = time.perf_counter() - t0

        for name_, D_, t_ in [
            ("Ours", D_ours, t_ours),
            ("RandTransDelete", D_b1, t_b1),
            ("RandPerturbation", D_b2, t_b2),
            ("BorderNoSafeSets", D_b3, t_b3),
        ]:
            m = evaluate_method_metrics(D_, F_full, S_trial, sigma)
            base_records.append(
                dict(method=name_, trial=trial, time_s=t_, **m)
            )

    base_df = pd.DataFrame(base_records)
    agg = base_df.groupby("method").agg(
        Priv_mean=("Priv", "mean"),
        Priv_std=("Priv", "std"),
        Util_mean=("Util_realized", "mean"),
        Util_std=("Util_realized", "std"),
        Time_mean=("time_s", "mean"),
        Time_std=("time_s", "std"),
    )
    print()
    print(agg)
    print()

    # Wilcoxon signed-rank: per-trial Util differences (Ours - baseline_k)
    ours_util = (
        base_df.query("method=='Ours'").sort_values("trial")["Util_realized"].values
    )
    print("Wilcoxon signed-rank tests (one-sided: Ours > baseline):")
    for b in ["RandTransDelete", "RandPerturbation", "BorderNoSafeSets"]:
        other = (
            base_df.query("method==@b").sort_values("trial")["Util_realized"].values
        )
        diff = ours_util - other
        if np.any(diff != 0):
            stat, p = st.wilcoxon(diff, alternative="greater")
            print(f"  Ours > {b}: stat={stat:.2f}, p={p:.4g}")
        else:
            print(f"  Ours vs {b}: all ties (p=1.0)")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_df.to_csv(out_dir / "baseline_results.csv", index=False)
    agg.to_csv(out_dir / "baseline_summary.csv")
    print()
    print(f"Wrote {out_dir / 'baseline_results.csv'}")
    print(f"Wrote {out_dir / 'baseline_summary.csv'}")


if __name__ == "__main__":
    main()
