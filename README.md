# AssayPilot

Minimal OpenADMET ExpansionRx few-shot transfer demo for LUMI.

The pipeline compares four leave-one-assay-out strategies:

- `none`: no pretraining
- `all`: pretrain on all source assays except the target
- `random`: pretrain on a random source subset
- `agent`: pretrain on an explainable agent-selected source subset

## Quick Start

```bash
python scripts/download_data.py
python scripts/inspect_data.py --data data/raw/openadmet_expansionrx
python scripts/make_features.py --config configs/smoke_test.yaml
python scripts/run_benchmark.py --config configs/smoke_test.yaml
python scripts/aggregate_results.py --results outputs/smoke/results_raw --out outputs/smoke/summary.csv
python scripts/plot_results.py --summary outputs/smoke/summary.csv --outdir outputs/smoke/plots
```

For the LUMI minimal run:

```bash
sbatch slurm/run_minimal_gpu.sh
```

For a container-based run, set `ASSAYPILOT_CONTAINER` to a ROCm PyTorch image with the dependencies installed, then submit:

```bash
sbatch slurm/run_minimal_container.sh
```

For the array run:

```bash
python scripts/make_experiment_grid.py --config configs/minimal_lumi.yaml --out outputs/minimal/grid.csv
sbatch slurm/run_array_gpu.sh
```

Edit `#SBATCH --account=project_xxx` and the working directory in the Slurm scripts before submitting.

## Outputs

The benchmark writes:

- raw experiment rows under `outputs/<run>/results_raw/`
- agent rankings under `outputs/<run>/rankings/`
- aggregate summary CSV
- few-shot curves, average-rank plot, selection heatmap, and negative-transfer plot
