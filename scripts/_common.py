"""Shared helpers for the experiment scripts."""
from __future__ import annotations

import argparse
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)


def parser(desc: str, trials: int) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--trials", type=int, default=trials, help=f"trials per setting (default {trials})")
    ap.add_argument("--quick", action="store_true", help="smoke test: 2 trials, small settings")
    return ap


def save(df: pd.DataFrame, name: str) -> Path:
    path = RESULTS / name
    df.to_csv(path, index=False)
    print(f"  -> wrote {path.relative_to(ROOT)} ({len(df)} rows)")
    return path


def summarize(df: pd.DataFrame, by: list[str], cols: list[str]) -> pd.DataFrame:
    """mean, std, median, q25, q75 per group (NaNs ignored)."""
    cols = [c for c in cols if c in df.columns]
    g = df.groupby(by, sort=False)[cols]
    parts = {
        "mean": g.mean(), "std": g.std(), "median": g.median(),
        "q25": g.quantile(0.25), "q75": g.quantile(0.75),
    }
    out = pd.concat(parts, axis=1)
    out.columns = [f"{c}_{stat}" for stat, c in out.columns]
    out["n_trials"] = g.size() if hasattr(g, "size") else df.groupby(by).size()
    return out.reset_index()


class Timer:
    def __init__(self, label: str):
        self.label = label

    def __enter__(self):
        self.t = time.time()
        print(f"\n=== {self.label} ===", flush=True)
        return self

    def __exit__(self, *a):
        print(f"=== done in {time.time() - self.t:.1f}s ===", flush=True)


def machine_info() -> dict:
    return dict(python=sys.version.split()[0], platform=platform.platform(),
                processor=platform.processor() or platform.machine())
