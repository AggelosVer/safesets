"""Script 05 — Per-phase wall-clock breakdown (Table 8).

Times each pipeline phase separately on one synthetic and one real dataset.
Output: results/phase_timing.csv
"""
from __future__ import annotations

import argparse
import random
import time
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from apin import (
    DATASETS,
    compute_safe_set,
    dependency_graph,
    download_dataset,
    generate_synthetic_db,
    load_fimi,
    mine_frequent_itemsets,
    realize,
    restrict_to_safe_set,
    solve_lp,
)

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


CONFIG = dict(n_trials=5, out_dir="results")


def time_phases(transactions: list, sigma: float, n_trials: int = 5) -> dict:
    timings: dict[str, list[float]] = defaultdict(list)
    items = sorted(set().union(*transactions))
    for trial in range(n_trials):
        rng = random.Random(8000 + trial)

        t0 = time.perf_counter()
        F = mine_frequent_itemsets(transactions, sigma)
        timings["P1_mining"].append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        G = dependency_graph(F, items)
        # Borders are implicit in F's level-wise structure
        timings["P2_borders"].append(time.perf_counter() - t0)

        # Phase 3 (border revision) is implicit in LP privacy constraints
        timings["P3_revision"].append(0.0)

        candidates = [X for X in F if 2 <= len(X) <= 4]
        if not candidates:
            continue
        S = set(rng.sample(candidates, min(3, len(candidates))))
        B = set().union(*S)

        t0 = time.perf_counter()
        C = compute_safe_set(B, F, G, items)
        F_C = restrict_to_safe_set(F, C)
        S_C = {X for X in S if set(X).issubset(C)}
        timings["P4_safe_set"].append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        fprime = solve_lp(F_C, S_C, sigma, 0.01)
        timings["P5_lp"].append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        _D_realized = realize(transactions, F_C, fprime, S_C, sigma, 0.01)
        timings["P6_realize"].append(time.perf_counter() - t0)

    return {phase: (np.mean(times), np.std(times)) for phase, times in timings.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=CONFIG["n_trials"])
    ap.add_argument("--out-dir", default=CONFIG["out_dir"])
    args = ap.parse_args()

    rows = []

    print(f"Phase timing: synthetic n=100, m=2000")
    syn_trans = generate_synthetic_db(100, 2000, seed=999)
    syn_phase = time_phases(syn_trans, sigma=0.05, n_trials=args.trials)
    rows.append(dict(dataset="synthetic_n100",
                     **{k: v[0] for k, v in syn_phase.items()},
                     **{f"{k}_std": v[1] for k, v in syn_phase.items()}))
    for k, (mean, std) in syn_phase.items():
        print(f"  {k:18s}: {mean*1000:8.2f} ms ± {std*1000:.2f} ms")

    print()
    print("Phase timing: retail")
    path = download_dataset("retail")
    if path is not None:
        retail_trans = load_fimi(path)
        retail_phase = time_phases(
            retail_trans,
            sigma=DATASETS["retail"]["sigma"],
            n_trials=max(2, args.trials // 2),
        )
        rows.append(dict(dataset="retail",
                         **{k: v[0] for k, v in retail_phase.items()},
                         **{f"{k}_std": v[1] for k, v in retail_phase.items()}))
        for k, (mean, std) in retail_phase.items():
            print(f"  {k:18s}: {mean*1000:8.2f} ms ± {std*1000:.2f} ms")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "phase_timing.csv", index=False)
    print()
    print(f"Wrote {out_dir / 'phase_timing.csv'}")


if __name__ == "__main__":
    main()
