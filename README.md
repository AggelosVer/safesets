# APIN-D-26-00857 — Revision experiments

Reproducible local Python project for running all experiments in the revised manuscript *Scalable Privacy-Preserving Data Mining with Safe Sets and Linear Programming* (Applied Intelligence, APIN-D-26-00857).

## Project layout

```
apin_local/
├── README.md                  # this file
├── requirements.txt           # pip dependencies
├── pyproject.toml             # editable install config
├── .vscode/                   # VS Code settings & debug configs
├── src/apin/                  # importable package: algorithms, data, metrics
├── scripts/                   # one script per experiment block
├── data/                      # FIMI .dat files (downloaded on first run)
└── results/                   # CSVs and figures (generated)
```

## Setup on macOS (M4 Max)

You have 64 GB of RAM and Apple Silicon — every part of this project will run comfortably. Estimated total runtime: **15–30 minutes** for the full version (all 6 datasets, 20 trials, full sensitivity grid).

### 1. Install Python (if not already)

Use Homebrew:
```bash
brew install python@3.11
```
Or pyenv. Avoid the macOS system Python.

### 2. Create and activate a virtual environment

```bash
cd path/to/apin_local
python3.11 -m venv .venv
source .venv/bin/activate
```

Your shell prompt should now show `(.venv)`.

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

This takes 1–2 minutes. Notable packages: `cvxpy`, `mlxtend`, `networkx`, `python-louvain`, `pandas`, `matplotlib`, `scipy`, `tqdm`, `highspy` (LP solver).

### 4. Install the local package in editable mode

```bash
pip install -e .
```

This makes `from apin import ...` work everywhere.

### 5. Open in VS Code

```bash
code .
```

When VS Code opens, it should auto-detect the `.venv` interpreter. If not, click the Python version in the bottom-right and pick `.venv/bin/python`.

## Run all experiments

The simplest path:

```bash
bash scripts/run_all.sh
```

This runs scripts 1–6 in sequence with sensible defaults and writes everything to `results/`.

Or run them individually:

```bash
python scripts/01_synthetic.py           # ~3 min
python scripts/02_real_benchmarks.py     # ~10–15 min (downloads on first run)
python scripts/03_sensitivity.py         # ~5 min
python scripts/04_baselines.py           # ~3 min
python scripts/05_phase_timing.py        # ~1 min
python scripts/06_print_latex_tables.py  # instant
```

Each script writes its CSVs and figures into `results/` and prints a progress summary.

## Outputs

After everything runs, `results/` contains:

| File | Purpose |
|---|---|
| `synthetic_results.csv` | Table 5 (manuscript) |
| `real_dataset_properties.csv` | Table 4 |
| `real_results.csv` | Table 6 |
| `sensitivity_results.csv` | Figure 2 raw data |
| `sensitivity.pdf`, `sensitivity.png` | Figure 2 |
| `baseline_results.csv`, `baseline_summary.csv` | Table 7 |
| `phase_timing.csv` | Table 8 |
| `latex_tables.txt` | LaTeX-ready snippets, paste into manuscript |

`results/latex_tables.txt` is what you paste over the `% TODO` markers in `main_revised.tex`.

## Run from VS Code

Two ways:

### A. Run scripts via terminal (simplest)

VS Code's integrated terminal (`Ctrl+\`` / `Cmd+\``) has the venv already activated. Just run:
```bash
python scripts/01_synthetic.py
```

### B. Debug a script with breakpoints

Open the script, set a breakpoint by clicking left of any line number, then press **F5**. The `.vscode/launch.json` is preconfigured for each script.

### C. Use the Jupyter notebook

`notebooks/explore.ipynb` lets you experiment interactively. Open it in VS Code; it will use the venv kernel.

## Adjusting trial counts

Each script has a `CONFIG` block at the top. To run with more trials:

```python
# In scripts/01_synthetic.py
CONFIG = dict(
    n_trials=50,           # was 20 -- more statistical power
    full_lp_for_all=True,  # was: only on the largest configs
)
```

With 64 GB of RAM you can also run the largest datasets (`kosarak`, `BMS-WebView-1`) at lower σ. Edit the `DATASETS` dictionary in `src/apin/data.py`:
```python
"kosarak": dict(url=..., sigma=0.005),  # was 0.02
```

## Troubleshooting

**`ImportError: cvxpy`**
Run `pip install cvxpy highspy` again. If it still fails, you may need Xcode command-line tools: `xcode-select --install`.

**`urllib.error.HTTPError: 403` from FIMI**
The FIMI server occasionally blocks repeated downloads. Retry after a minute, or download the `.dat` files manually from `http://fimi.uantwerpen.be/data/` and put them in `data/`.

**Slow `chess` or `mushroom`**
Both are dense and produce large frequent-itemset families. Their LPs are slow per trial. If you want to skip: edit `scripts/02_real_benchmarks.py` and remove them from `DATASETS_TO_RUN`. The manuscript already discusses dense graphs as a regime where safe sets help less.

**Memory pressure (very unlikely on M4 Max with 64 GB)**
The peak working set on `kosarak` at σ=0.02 is ~2 GB.

## Citation

If you use or modify this code, please cite:

```bibtex
@article{verykios2026safe,
  author  = {Verykios, A. and Kaporis, A. C. and Feretzakis, G. and Paxinou, E. and Stavropoulos, E. C.},
  title   = {Scalable Privacy-Preserving Data Mining with Safe Sets and Linear Programming},
  journal = {Applied Intelligence},
  year    = {2026},
  note    = {Under review (APIN-D-26-00857)}
}
```
