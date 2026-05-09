#!/usr/bin/env bash
# Run all experiments end-to-end. Activates the venv if it exists.
set -euo pipefail

cd "$(dirname "$0")/.."

if [ -d .venv ]; then
    # shellcheck disable=SC1091
    source .venv/bin/activate
fi

mkdir -p results

echo "================================================================"
echo "01 — Synthetic experiments"
echo "================================================================"
python scripts/01_synthetic.py

echo
echo "================================================================"
echo "02 — Real benchmarks"
echo "================================================================"
python scripts/02_real_benchmarks.py

echo
echo "================================================================"
echo "03 — Sensitivity sweep"
echo "================================================================"
python scripts/03_sensitivity.py

echo
echo "================================================================"
echo "04 — Baselines"
echo "================================================================"
python scripts/04_baselines.py

echo
echo "================================================================"
echo "05 — Phase timing"
echo "================================================================"
python scripts/05_phase_timing.py

echo
echo "================================================================"
echo "06 — LaTeX-ready table snippets"
echo "================================================================"
python scripts/06_print_latex_tables.py

echo
echo "All done. Inputs for the manuscript are in results/."
