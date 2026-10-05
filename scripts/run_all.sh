#!/usr/bin/env bash
# Run all second-round experiments.
#   bash scripts/run_all.sh           full run (see README for expected time)
#   bash scripts/run_all.sh --quick   smoke test (a few minutes)
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d .venv ] && source .venv/bin/activate
mkdir -p results logs
Q="${1:-}"
run () { echo; echo "######## $1 ########"; python "scripts/$1" $Q 2>&1 | tee "logs/${1%.py}.log"; }
python scripts/00_download_data.py 2>&1 | tee logs/00_download_data.log
run 01_synthetic.py
run 02_real_benchmarks.py
run 03_sensitivity.py
run 04_baselines.py
run 05_scalability.py
run 06_multi_query.py
run 07_inference_attack.py
run 08_summarize.py
echo; echo "All done. Send back the whole results/ and logs/ folders."
