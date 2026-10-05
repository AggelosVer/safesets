# SafeSets — APIN-D-26-00857 experiments (v1.1)

Reference implementation and experiment scripts for the manuscript
*Scalable Privacy-Preserving Data Mining with Safe Sets and Linear Programming*
(Applied Intelligence, APIN-D-26-00857). See `CHANGELOG.md` for what changed in
v1.1 (second revision round).

## Setup (macOS / Linux, Python 3.10–3.12)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

## Run

```bash
bash scripts/run_all.sh --quick   # smoke test, ~2 minutes
bash scripts/run_all.sh           # full run
```

Datasets are downloaded automatically into `data/` by `scripts/00_download_data.py`
(MD5-verified). All outputs go to `results/`; `results/REPORT.md` is a
human-readable summary of every table. Each script can also be run alone and
accepts `--trials N` and `--quick`.

| Script | Output | Purpose |
|---|---|---|
| 00_download_data.py | real_dataset_check.csv | download and verify benchmarks |
| 01_synthetic.py | synthetic_raw/summary.csv | Table 4 (6 synthetic configurations) |
| 02_real_benchmarks.py | real_properties/raw/summary.csv | Mushroom, Chess, Retail, T10I4D100K |
| 03_sensitivity.py | sensitivity_raw/summary.csv | σ, ε, \|S\| sweeps |
| 04_baselines.py | baselines_raw/summary.csv | all methods, same protocol |
| 05_scalability.py | scalability_raw/summary.csv | item vs. transaction scaling |
| 06_multi_query.py | multi_query_raw/summary.csv | multi-query cost |
| 07_inference_attack.py | inference_raw/band/summary.csv | inference attack |
| 08_summarize.py | REPORT.md | collected tables |

## Results reported in the manuscript

The `results/` folder contains the exact outputs used in the revised
manuscript (raw per-trial CSVs, summaries, and `REPORT.md`). They were
produced with this code on a single core of an Intel Xeon @ 2.10 GHz with
4 GB RAM (Linux x86_64, Python 3.12.3, numpy 2.4.4, scipy 1.17.1,
cvxpy 1.9.3 with HiGHS 1.15.1, networkx 3.6.1, pandas 3.0.2). Re-running
`bash scripts/run_all.sh` regenerates them; quality metrics are deterministic
given the seeds, while absolute times depend on the machine.

## Manual download (only if automatic download fails)

Place the files in `data/` with these names (one transaction per line,
space-separated integers): `mushroom.dat`, `chess.dat`, `retail.dat`,
`T10I4D100K.dat`, `accidents.dat`. Sources are listed in `src/apin/data.py`.

## Citation

```bibtex
@article{verykios2026safe,
  author  = {Verykios, A. and Kaporis, A. C. and Feretzakis, G. and Paxinou, E. and Stavropoulos, E. C.},
  title   = {Scalable Privacy-Preserving Data Mining with Safe Sets and Linear Programming},
  journal = {Applied Intelligence},
  year    = {2026},
  note    = {Under review (APIN-D-26-00857)}
}
```
