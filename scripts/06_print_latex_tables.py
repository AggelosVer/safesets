"""Script 06 — Print LaTeX-ready table snippets for the manuscript.

Reads the CSVs produced by scripts 01-05 and prints (and saves) LaTeX rows
that can be pasted directly into main_revised.tex over the % TODO placeholders.

Output: results/latex_tables.txt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from apin import SYNTHETIC_CONFIGS


def fmt_pm(mean: float, std: float, fmt: str = "{:.1f}") -> str:
    if np.isnan(mean):
        return "n/a"
    if np.isnan(std):
        return fmt.format(mean)
    return f"{fmt.format(mean)} ({fmt.format(std)})"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="results")
    ap.add_argument("--out", default="results/latex_tables.txt")
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    lines: list[str] = []

    def emit(s: str = "") -> None:
        print(s)
        lines.append(s)

    def safe_read_csv(path: Path):
        """Read a CSV unless it's empty/missing. Returns None if unusable."""
        if not path.exists():
            return None
        if path.stat().st_size == 0:
            return None
        try:
            df = pd.read_csv(path)
        except pd.errors.EmptyDataError:
            return None
        if len(df) == 0:
            return None
        return df

    # ---- Table 5: Synthetic results -----------------------------------------
    emit("=" * 70)
    emit("Table 5 — Synthetic results")
    emit("=" * 70)
    syn_path = in_dir / "synthetic_results.csv"
    syn = safe_read_csv(syn_path)
    if syn is not None:
        emit("Replace the rows in `tab:experiments` (Section 9.4) with:")
        emit("")
        for _, r in syn.iterrows():
            spd = (
                f"{r['Speedup_mean']:.2f}$\\times$ ({r['Speedup_std']:.2f})"
                if not np.isnan(r.get("Speedup_mean", np.nan))
                else "n/a"
            )
            emit(
                f"{int(r['n_items']):3d} & {int(r['n_trans']):4d} & "
                f"{int(r['n_F_mean']):3d} & {r['rho_mean']:.3f} & "
                f"{r['size_C_mean']:.1f} ({r['size_C_std']:.1f}) & "
                f"{fmt_pm(r['DimRed_mean'], r['DimRed_std'])} & "
                f"{spd} & "
                f"{fmt_pm(r['Util_LP_mean'], r['Util_LP_std'])} & "
                f"{fmt_pm(r['Priv_mean'], r['Priv_std'])} & "
                f"{fmt_pm(r['Fid_mean'], r['Fid_std'])} \\\\"
            )
    else:
        emit(f"(no usable {syn_path}; run scripts/01_synthetic.py)")

    # ---- Table 4: Real dataset properties -----------------------------------
    emit("")
    emit("=" * 70)
    emit("Table 4 — Real dataset properties")
    emit("=" * 70)
    props_path = in_dir / "real_dataset_properties.csv"
    props = safe_read_csv(props_path)
    if props is not None:
        for _, r in props.iterrows():
            emit(
                f"\\texttt{{{r['dataset']}}} & {int(r['n_items'])} & {int(r['n_trans'])} & "
                f"{r['sigma']:g} & {int(r['n_F'])} & {r['rho']:.4f} & {r['Q']:.3f} \\\\"
            )
    else:
        emit(f"(no usable {props_path}; run scripts/02_real_benchmarks.py)")

    # ---- Table 6: Real-data results -----------------------------------------
    emit("")
    emit("=" * 70)
    emit("Table 6 — Real-data results")
    emit("=" * 70)
    real_path = in_dir / "real_results.csv"
    real = safe_read_csv(real_path)
    if real is not None:
        for _, r in real.iterrows():
            spd = (
                f"{r['Speedup_mean']:.2f}$\\times$ ({r['Speedup_std']:.2f})"
                if not np.isnan(r.get("Speedup_mean", np.nan))
                else "n/a"
            )
            emit(
                f"\\texttt{{{r['dataset']}}} & "
                f"{fmt_pm(r['DimRed_mean'], r['DimRed_std'])} & "
                f"{spd} & "
                f"{fmt_pm(r['Util_LP_mean'], r['Util_LP_std'])} & "
                f"{fmt_pm(r['Priv_mean'], r['Priv_std'])} & "
                f"{fmt_pm(r['Fid_mean'], r['Fid_std'])} \\\\"
            )
    else:
        emit(f"(no usable {real_path}; run scripts/02_real_benchmarks.py)")

    # ---- Table 7: Baselines --------------------------------------------------
    emit("")
    emit("=" * 70)
    emit("Table 7 — Baseline comparison")
    emit("=" * 70)
    base_path = in_dir / "baseline_summary.csv"
    base = safe_read_csv(base_path)
    if base is not None:
        for _, r in base.iterrows():
            method = r.get("method", r.iloc[0])
            emit(
                f"{method} & "
                f"{fmt_pm(r['Priv_mean'], r['Priv_std'])} & "
                f"{fmt_pm(r['Util_mean'], r['Util_std'])} & "
                f"{fmt_pm(r['Time_mean'], r['Time_std'], fmt='{:.2f}')} \\\\"
            )
    else:
        emit(f"(no usable {base_path}; run scripts/04_baselines.py)")

    # ---- Table 8: Phase timing ----------------------------------------------
    emit("")
    emit("=" * 70)
    emit("Table 8 — Per-phase wall-clock")
    emit("=" * 70)
    phase_path = in_dir / "phase_timing.csv"
    phase = safe_read_csv(phase_path)
    if phase is not None:
        emit(phase.to_string(index=False))
        emit("")
        emit("LaTeX rows (times in ms):")
        for _, r in phase.iterrows():
            cells = [r["dataset"]]
            for col in ["P1_mining", "P2_borders", "P3_revision",
                        "P4_safe_set", "P5_lp", "P6_realize"]:
                v = r[col] * 1000.0  # ms
                cells.append(f"{v:.2f}")
            emit(" & ".join(cells) + r" \\")
    else:
        emit(f"(no usable {phase_path}; run scripts/05_phase_timing.py)")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines))
    print()
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
