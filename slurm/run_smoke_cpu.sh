#!/bin/bash
#SBATCH --job-name=assaypilot-smoke
#SBATCH --account=project_xxx
#SBATCH --partition=small
#SBATCH --time=00:20:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

cd /scratch/project_xxx/$USER/assaypilot
mkdir -p logs
export HF_HOME=$PWD/.cache/huggingface
export TORCH_HOME=$PWD/.cache/torch
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1

source /scratch/project_xxx/$USER/assaypilot-venv/bin/activate

python scripts/download_data.py
python scripts/make_features.py --config configs/smoke_test.yaml
python scripts/run_benchmark.py --config configs/smoke_test.yaml
python scripts/aggregate_results.py --results outputs/smoke/results_raw --out outputs/smoke/summary.csv
python scripts/plot_results.py --summary outputs/smoke/summary.csv --outdir outputs/smoke/plots

