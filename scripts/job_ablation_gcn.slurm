#!/bin/bash
#SBATCH --job-name=ablate_gcn
#SBATCH --output=/lustre/home/dante/BigDataBowl/slurm_outputs/ablate_gcn_%j.out
#SBATCH --error=/lustre/home/dante/BigDataBowl/slurm_outputs/ablate_gcn_%j.err
#SBATCH --account=p037
#SBATCH --partition=gpu
#SBATCH --gres=gpu:MI210:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=36:00:00

set -euo pipefail

echo "--- Starting strict ablation condition: vanilla GCN ---"
date

PROJECT_ROOT="${PROJECT_ROOT:-/lustre/home/dante/BigDataBowl}"
PYTHON_BIN="${PYTHON_BIN:-/lustre/proyectos/p037/env_bdb/bin/python}"
PLAYS_PATH="${PLAYS_PATH:-/lustre/proyectos/p037/datasets/processed/plays_processed.parquet}"
ABLATION_ROOT="${ABLATION_ROOT:-${PROJECT_ROOT}/paper_outputs/rgcn_vs_gcn}"
ENCODER_TYPE="gcn"

SEED="${SEED:-42}"
EPOCHS="${EPOCHS:-400}"
BATCH_SIZE="${BATCH_SIZE:-1024}"
LR="${LR:-5e-5}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-5}"
MASK_PROB="${MASK_PROB:-0.25}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-10}"
NUM_WORKERS="${NUM_WORKERS:-4}"

SUPPLEMENTARY_PATH="${SUPPLEMENTARY_PATH:-}"
if [[ -z "${SUPPLEMENTARY_PATH}" ]]; then
  for candidate in \
    "${PROJECT_ROOT}/supplementary_data.csv" \
    "/lustre/proyectos/p037/datasets/raw/114239_nfl_competition_files_published_analytics_final/supplementary_data.csv"; do
    if [[ -f "${candidate}" ]]; then
      SUPPLEMENTARY_PATH="${candidate}"
      break
    fi
  done
fi

if [[ -z "${SUPPLEMENTARY_PATH}" || ! -f "${SUPPLEMENTARY_PATH}" ]]; then
  echo "[ERROR] supplementary_data.csv not found. Set SUPPLEMENTARY_PATH explicitly." >&2
  exit 1
fi

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "[WARN] PYTHON_BIN not executable at ${PYTHON_BIN}. Falling back to python in PATH."
  PYTHON_BIN="$(command -v python || true)"
fi

if [[ -z "${PYTHON_BIN}" ]]; then
  echo "[ERROR] Could not resolve python executable." >&2
  exit 1
fi

if [[ ! -f "${PLAYS_PATH}" ]]; then
  echo "[ERROR] plays parquet not found at ${PLAYS_PATH}" >&2
  exit 1
fi

module load rocm/6.2.3

export PATH="/lustre/proyectos/p037/env_bdb/bin:${PATH}"
export LD_LIBRARY_PATH="/lustre/proyectos/p037/env_bdb/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

COND_ROOT="${ABLATION_ROOT}/${ENCODER_TYPE}"
mkdir -p "${COND_ROOT}/models" "${COND_ROOT}/embeddings" "${COND_ROOT}/clusters" "${COND_ROOT}/metrics" "${COND_ROOT}/logs"

BACKBONE_PATH="${COND_ROOT}/models/backbone_ssl_${ENCODER_TYPE}.pth"
LOSS_PLOT_PATH="${COND_ROOT}/models/train_loss_${ENCODER_TYPE}.png"
EMBEDDINGS_PATH="${COND_ROOT}/embeddings/embeddings_playlevel_${ENCODER_TYPE}.parquet"
BASELINE_METRICS_PATH="${COND_ROOT}/metrics/metrics_playlevel_baseline_${ENCODER_TYPE}.parquet"
SUPERVISED_METRICS_PATH="${COND_ROOT}/metrics/metrics_playlevel_supervised_${ENCODER_TYPE}.parquet"

cat > "${COND_ROOT}/run_manifest.txt" <<EOF
condition=${ENCODER_TYPE}
seed=${SEED}
epochs=${EPOCHS}
batch_size=${BATCH_SIZE}
lr=${LR}
weight_decay=${WEIGHT_DECAY}
mask_prob=${MASK_PROB}
checkpoint_every=${CHECKPOINT_EVERY}
num_workers=${NUM_WORKERS}
plays_path=${PLAYS_PATH}
supplementary_path=${SUPPLEMENTARY_PATH}
project_root=${PROJECT_ROOT}
python_bin=${PYTHON_BIN}
EOF

cd "${PROJECT_ROOT}"


echo "[STEP 1/5] Train SSL backbone (${ENCODER_TYPE})"
"${PYTHON_BIN}" model/train_ssl.py \
  --encoder-type "${ENCODER_TYPE}" \
  --parquet-path "${PLAYS_PATH}" \
  --out-backbone "${BACKBONE_PATH}" \
  --out-loss-plot "${LOSS_PLOT_PATH}" \
  --epochs "${EPOCHS}" \
  --batch-size "${BATCH_SIZE}" \
  --lr "${LR}" \
  --weight-decay "${WEIGHT_DECAY}" \
  --seed "${SEED}" \
  --checkpoint-every "${CHECKPOINT_EVERY}" \
  --mask-prob "${MASK_PROB}" \
  --num-workers "${NUM_WORKERS}"

echo "[STEP 2/5] Extract embeddings (${ENCODER_TYPE})"
DATA_PATH="${PLAYS_PATH}" \
BACKBONE_PATH="${BACKBONE_PATH}" \
OUTPUT_PATH="${EMBEDDINGS_PATH}" \
ENCODER_TYPE="${ENCODER_TYPE}" \
"${PYTHON_BIN}" scripts/extract_embeddings.py

echo "[STEP 3/5] Build archetypes (${ENCODER_TYPE})"
"${PYTHON_BIN}" scripts/build_archetypes_kmeans.py \
  --input-embeddings "${EMBEDDINGS_PATH}" \
  --out-dir "${COND_ROOT}/clusters" \
  --seed "${SEED}"

echo "[STEP 4/5] Compute baseline metrics (${ENCODER_TYPE})"
METADATA_PATH="${EMBEDDINGS_PATH}" \
UMAP_PATH="${COND_ROOT}/clusters/UMAP_embeddings.npy" \
PCA_PATH="${COND_ROOT}/clusters/PCA_embeddings.npy" \
AIDEAL_PATH="${COND_ROOT}/clusters/A_ideal_best.parquet" \
OUT_PATH="${BASELINE_METRICS_PATH}" \
"${PYTHON_BIN}" scripts/compute_metrics_playlevel.py

echo "[STEP 5/5] Train supervised calibration head (${ENCODER_TYPE})"
METRICS_PATH="${BASELINE_METRICS_PATH}" \
SUPP_PATH="${SUPPLEMENTARY_PATH}" \
OUT_PATH="${SUPERVISED_METRICS_PATH}" \
BASE_DIR="${COND_ROOT}" \
RAW_DIR="$(dirname "${SUPPLEMENTARY_PATH}")" \
"${PYTHON_BIN}" scripts/train_dci_head.py

echo "--- Finished strict ablation condition: vanilla GCN ---"
date
