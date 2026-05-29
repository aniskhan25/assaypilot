#!/bin/bash
#SBATCH --job-name=assaypilot-cont
#SBATCH --account=project_xxx
#SBATCH --partition=small-g
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

cd /scratch/project_xxx/$USER/assaypilot
mkdir -p logs
export HF_HOME=$PWD/.cache/huggingface
export TORCH_HOME=$PWD/.cache/torch
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1

: "${ASSAYPILOT_CONTAINER:?Set ASSAYPILOT_CONTAINER to a ROCm PyTorch Apptainer/Singularity image}"

singularity exec --rocm "$ASSAYPILOT_CONTAINER" python scripts/download_data.py
singularity exec --rocm "$ASSAYPILOT_CONTAINER" python scripts/make_features.py --config configs/minimal_lumi.yaml
singularity exec --rocm "$ASSAYPILOT_CONTAINER" python scripts/run_benchmark.py --config configs/minimal_lumi.yaml
singularity exec --rocm "$ASSAYPILOT_CONTAINER" python scripts/aggregate_results.py --results outputs/minimal/results_raw --out outputs/minimal/summary.csv
singularity exec --rocm "$ASSAYPILOT_CONTAINER" python scripts/plot_results.py --summary outputs/minimal/summary.csv --outdir outputs/minimal/plots

