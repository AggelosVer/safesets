"""Script 07 - inference attack on hidden itemsets (reviewer R4 #2).

After sanitization, an adversary holding D' bounds the ORIGINAL support of each
hidden itemset X using the supports of its subsets (complete deduction rules
of Calders & Goethals 2002; see apin/inference.py). Reported per setting:
  proven_pct    % of hidden itemsets the adversary can PROVE were frequent
  possible_pct  % whose released statistics are consistent with f(X) >= sigma
  err_*         absolute error of three estimators of f(X)
  width_*       width of the inferred interval from D' and from D
  band stats    how many itemsets of D' lie in [sigma - 2 eps, sigma) and what
                share of them is sensitive (threshold-signature check)
Output: results/inference_raw.csv (per sensitive itemset),
        results/inference_band.csv (per trial), results/inference_summary.csv
"""
from __future__ import annotations

import pandas as pd
from tqdm.auto import tqdm

from _common import Timer, parser, save, summarize
from apin import (DATASETS, SupportIndex, attack_one, generate_synthetic_db, load_dataset,
                  mine_frequent_itemsets, run_one_trial)


def main() -> None:
    args = parser(__doc__, 20).parse_args()
    trials = 2 if args.quick else args.trials
    names = ["mushroom"] if args.quick else ["mushroom", "chess", "retail", "T10I4D100K"]
    settings = [("synthetic_n100_m2000", None, 0.05)] + [(n, n, DATASETS[n]["sigma"]) for n in names]
    if args.quick:
        settings = [("synthetic_n50_m500", None, 0.10)] + settings[1:]
    rows, band = [], []
    with Timer(f"Inference attack: {trials} trials x {len(settings)} settings"):
        for setting, dname, sigma in settings:
            real = load_dataset(dname) if dname else None
            F_real = mine_frequent_itemsets(real, sigma) if real is not None else None
            for t in tqdm(range(trials), desc=setting):
                if real is None:
                    n, m = (50, 500) if "n50" in setting else (100, 2000)
                    D, F = generate_synthetic_db(n, m, seed=200_000 + t), None
                else:
                    D, F = real, F_real
                res = run_one_trial(D, sigma, random_state=6000 + t, F_pre=F, t_mine_pre=0.0,
                                    also_full_lp=False, also_full_pipeline=False, return_artifacts=True)
                if not res:
                    continue
                row, art = res
                eps = row["eps"]
                io, ir = SupportIndex(D), SupportIndex(art["D_real"])
                for a in attack_one(D, art["D_real"], art["S"], sigma, eps, io, ir):
                    rows.append(dict(setting=setting, trial=t, sigma=sigma, eps=eps, **a))
                low = max(sigma - 2 * eps, 1e-6)
                Fp = mine_frequent_itemsets(art["D_real"], low)
                in_band = [X for X, s in Fp.items() if s < sigma]
                band.append(dict(setting=setting, trial=t, band_total=len(in_band),
                                 band_sensitive=sum(1 for X in in_band if X in art["S"]),
                                 n_sensitive=len(art["S"])))
    df = pd.DataFrame(rows)
    save(df, "inference_raw.csv")
    bd = pd.DataFrame(band)
    bd["sensitive_share_of_band_pct"] = 100 * bd["band_sensitive"] / bd["band_total"].clip(lower=1)
    save(bd, "inference_band.csv")
    df["proven_pct"] = 100 * df["proven"]
    df["possible_pct"] = 100 * df["possible"]
    df["proven_orig_pct"] = 100 * df["proven_orig"]
    save(summarize(df, ["setting"], ["proven_pct", "possible_pct", "proven_orig_pct", "err_released",
                                     "err_mid", "err_upper", "width_rel", "width_orig", "f_orig",
                                     "supp_released"]), "inference_summary.csv")


if __name__ == "__main__":
    main()
