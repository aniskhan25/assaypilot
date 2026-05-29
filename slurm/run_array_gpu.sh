#!/bin/bash
#SBATCH --job-name=assaypilot-array
#SBATCH --account=project_xxx
#SBATCH --partition=small-g
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --array=0-53
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail

cd /scratch/project_xxx/$USER/assaypilot
mkdir -p logs
export HF_HOME=$PWD/.cache/huggingface
export TORCH_HOME=$PWD/.cache/torch
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1

source /scratch/project_xxx/$USER/assaypilot-venv/bin/activate

python scripts/run_benchmark.py \
  --config configs/minimal_lumi.yaml \
  --grid outputs/minimal/grid.csv \
  --array-id "$SLURM_ARRAY_TASK_ID"

