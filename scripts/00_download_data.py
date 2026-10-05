"""Script 00 - download and verify the real benchmark datasets.

Downloads Mushroom, Chess, Retail, T10I4D100K (and Accidents) from verified
public mirrors into data/, checks the MD5 checksum, and prints the reference
statistics (transactions, items, average transaction length).
Output: results/real_dataset_check.csv
"""
from __future__ import annotations

import hashlib

import pandas as pd

from _common import save
from apin import DATASETS, download_dataset, load_fimi


def main() -> None:
    rows = []
    for name, info in DATASETS.items():
        path = download_dataset(name)
        if path is None:
            rows.append(dict(dataset=name, ok=False))
            continue
        md5 = hashlib.md5(path.read_bytes()).hexdigest()
        D = load_fimi(path)
        n_items = len(set().union(*D))
        avg = sum(len(t) for t in D) / len(D)
        ok = (len(D) == info["n_trans"]) and (n_items == info["n_items"])
        rows.append(dict(dataset=name, ok=ok, md5_match=(md5 == info["md5"]), n_trans=len(D),
                         n_items=n_items, avg_len=round(avg, 2), sigma_used=info["sigma"]))
        print(f"  {name:12s} trans={len(D):7d} items={n_items:6d} avg_len={avg:6.2f} "
              f"stats_ok={ok} md5_ok={md5 == info['md5']}")
    save(pd.DataFrame(rows), "real_dataset_check.csv")
    if not all(r.get("ok") for r in rows):
        print("\n!! Some datasets failed. See README section 'Manual download'.")


if __name__ == "__main__":
    main()
