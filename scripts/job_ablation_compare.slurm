#!/bin/bash
#SBATCH --job-name=ablate_compare
#SBATCH --output=/lustre/home/dante/BigDataBowl/slurm_outputs/ablate_compare_%j.out
#SBATCH --error=/lustre/home/dante/BigDataBowl/slurm_outputs/ablate_compare_%j.err
#SBATCH --account=p037
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00

set -euo pipefail

echo "--- Starting strict R-GCN vs GCN comparison ---"
date

PROJECT_ROOT="${PROJECT_ROOT:-/lustre/home/dante/BigDataBowl}"
PYTHON_BIN="${PYTHON_BIN:-/lustre/proyectos/p037/env_bdb/bin/python}"
ABLATION_ROOT="${ABLATION_ROOT:-${PROJECT_ROOT}/paper_outputs/rgcn_vs_gcn}"
SEED="${SEED:-42}"
N_BOOTSTRAP="${N_BOOTSTRAP:-2000}"
TEST_SIZE="${TEST_SIZE:-0.2}"
MATCH_TOLERANCE="${MATCH_TOLERANCE:-0.002}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "[WARN] PYTHON_BIN not executable at ${PYTHON_BIN}. Falling back to python in PATH."
  PYTHON_BIN="$(command -v python || true)"
fi

if [[ -z "${PYTHON_BIN}" ]]; then
  echo "[ERROR] Could not resolve python executable." >&2
  exit 1
fi

export PATH="/lustre/proyectos/p037/env_bdb/bin:${PATH}"
export LD_LIBRARY_PATH="/lustre/proyectos/p037/env_bdb/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

RGCN_SUPERVISED="${ABLATION_ROOT}/rgcn/metrics/metrics_playlevel_supervised_rgcn.parquet"
GCN_SUPERVISED="${ABLATION_ROOT}/gcn/metrics/metrics_playlevel_supervised_gcn.parquet"
COMPARE_OUT_DIR="${ABLATION_ROOT}/comparison"

if [[ ! -f "${RGCN_SUPERVISED}" ]]; then
  echo "[ERROR] Missing R-GCN supervised metrics at ${RGCN_SUPERVISED}" >&2
  exit 1
fi

if [[ ! -f "${GCN_SUPERVISED}" ]]; then
  echo "[ERROR] Missing GCN supervised metrics at ${GCN_SUPERVISED}" >&2
  exit 1
fi

mkdir -p "${COMPARE_OUT_DIR}"

cat > "${COMPARE_OUT_DIR}/comparison_manifest.txt" <<EOF
seed=${SEED}
n_bootstrap=${N_BOOTSTRAP}
test_size=${TEST_SIZE}
match_tolerance=${MATCH_TOLERANCE}
rgcn_supervised=${RGCN_SUPERVISED}
gcn_supervised=${GCN_SUPERVISED}
project_root=${PROJECT_ROOT}
python_bin=${PYTHON_BIN}
EOF

cd "${PROJECT_ROOT}"

"${PYTHON_BIN}" scripts/rgcn_vs_gcn_ablation.py \
  --rgcn-supervised "${RGCN_SUPERVISED}" \
  --gcn-supervised "${GCN_SUPERVISED}" \
  --out-dir "${COMPARE_OUT_DIR}" \
  --seed "${SEED}" \
  --test-size "${TEST_SIZE}" \
  --n-bootstrap "${N_BOOTSTRAP}" \
  --match-tolerance "${MATCH_TOLERANCE}"

echo "--- Comparison complete ---"
echo "[INFO] Primary table: ${COMPARE_OUT_DIR}/rgcn_vs_gcn_comparison.csv"
echo "[INFO] Wilcoxon: ${COMPARE_OUT_DIR}/rgcn_vs_gcn_wilcoxon.csv"
date
