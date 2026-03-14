#!/bin/bash

# ==============================================================================
# DESCRIPTION:
#   Submits a CPU job to train the supervised DCI calibrator head and export
#   metrics_playlevel_supervised.parquet plus the calibrator model.
# ==============================================================================

# --- SLURM Job Configuration ---
#SBATCH --job-name=train_dci_head
#SBATCH --output=/lustre/home/dante/BigDataBowl/slurm_outputs/train_dci_head_%j.out
#SBATCH --error=/lustre/home/dante/BigDataBowl/slurm_outputs/train_dci_head_%j.err

#SBATCH --account=p037
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00

echo "--- Starting DCI head training ---"
date

# --- 1. Environment Configuration ---
export PATH="/lustre/proyectos/p037/env_bdb/bin:$PATH"
export LD_LIBRARY_PATH="/lustre/proyectos/p037/env_bdb/lib:$LD_LIBRARY_PATH"
export PYTHONPATH="/lustre/home/dante/BigDataBowl:$PYTHONPATH"

echo "Active Python executable:"
which python
python --version

# --- 2. Execution ---
cd /lustre/home/dante/BigDataBowl

echo "Running train_dci_head.py..."
python scripts/train_dci_head.py

echo "--- DCI head training completed ---"
date
