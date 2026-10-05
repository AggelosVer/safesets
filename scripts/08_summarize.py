"""Script 08 - collect everything into results/REPORT.md (human-readable) and
results/ALL_RESULTS.zip-ready folder. Run after scripts 01-07.
Reports median and IQR next to mean +- std, because several timing metrics
are heavy-tailed (reviewer R3 on the variability of the speedup).
"""
from __future__ import annotations

import pandas as pd

from _common import RESULTS, machine_info


def fmt(df: pd.DataFrame, keys: list[str], cols: list[str], digits: int = 2) -> str:
    out = []
    head = keys + [f"{c} mean±sd [median; IQR]" for c in cols]
    out.append("| " + " | ".join(head) + " |")
    out.append("|" + "---|" * len(head))
    for _, r in df.iterrows():
        cells = [str(r[k]) for k in keys]
        for c in cols:
            if f"{c}_mean" not in r or pd.isna(r[f"{c}_mean"]):
                cells.append("n/a")
                continue
            cells.append(f"{r[f'{c}_mean']:.{digits}f}±{r[f'{c}_std']:.{digits}f} "
                         f"[{r[f'{c}_median']:.{digits}f}; {r[f'{c}_q25']:.{digits}f}–{r[f'{c}_q75']:.{digits}f}]")
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


SECTIONS = [
    ("Real dataset check", "real_dataset_check.csv", None, None),
    ("Real dataset properties", "real_properties.csv", None, None),
    ("Synthetic (Table 4)", "synthetic_summary.csv", ["config"],
     ["size_C", "DimRed", "Util_LP", "Util_R_all", "Priv", "Fid", "Speedup", "Speedup_E2E", "t_e2e_safe", "t_e2e_full"]),
    ("Real benchmarks", "real_summary.csv", ["dataset"],
     ["size_C", "DimRed", "Util_LP", "Util_R_all", "Priv", "Fid", "Speedup", "Speedup_E2E", "t_e2e_safe", "t_e2e_full"]),
    ("Baselines (same protocol)", "baselines_summary.csv", ["setting", "method"],
     ["Priv", "Util_realized", "lost_pct", "time_s"]),
    ("Sensitivity", "sensitivity_summary.csv", ["setting", "factor", "value"],
     ["Util_R_all", "Priv", "Fid", "lost_pct", "t_e2e_safe"]),
    ("Scalability", "scalability_summary.csv", ["axis", "cfg_items", "cfg_trans"],
     ["n_F", "size_C", "t_e2e_safe", "t_e2e_full", "Speedup", "Speedup_E2E"]),
    ("Multi-query", "multi_query_summary.csv", ["setting", "r"],
     ["sep_total_s", "union_total_s", "sep_mean_size_C", "union_size_C", "sep_inconsistent_pct",
      "sep_mean_Util_R_all", "union_Util_R_all"]),
    ("Inference attack", "inference_summary.csv", ["setting"],
     ["proven_pct", "possible_pct", "proven_orig_pct", "err_released", "err_upper", "width_rel", "width_orig"]),
]


def main() -> None:
    lines = ["# APIN-D-26-00857 — second-round results (v1.1)", "",
             f"Machine: {machine_info()}", ""]
    for title, fname, keys, cols in SECTIONS:
        path = RESULTS / fname
        lines += [f"## {title}", ""]
        if not path.exists():
            lines += [f"_missing: {fname}_", ""]
            continue
        df = pd.read_csv(path)
        lines += [df.to_markdown(index=False) if keys is None else fmt(df, keys, cols), ""]
    band = RESULTS / "inference_band.csv"
    if band.exists():
        b = pd.read_csv(band).groupby("setting")[["band_total", "band_sensitive", "sensitive_share_of_band_pct"]].mean()
        lines += ["## Threshold band [sigma-2eps, sigma) in D'", "", b.round(2).to_markdown(), ""]
    (RESULTS / "REPORT.md").write_text("\n".join(lines))
    print(f"  -> wrote results/REPORT.md")


if __name__ == "__main__":
    main()
