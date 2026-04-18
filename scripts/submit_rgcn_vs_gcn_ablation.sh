#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "Submitting strict ablation jobs from ${SCRIPT_DIR}"

RGCN_SUBMIT_OUTPUT="$(sbatch "${SCRIPT_DIR}/job_ablation_rgcn.slurm")"
RGCN_JOB_ID="$(echo "${RGCN_SUBMIT_OUTPUT}" | awk '{print $4}')"

echo "R-GCN job submitted: ${RGCN_JOB_ID}"

GCN_SUBMIT_OUTPUT="$(sbatch "${SCRIPT_DIR}/job_ablation_gcn.slurm")"
GCN_JOB_ID="$(echo "${GCN_SUBMIT_OUTPUT}" | awk '{print $4}')"

echo "GCN job submitted: ${GCN_JOB_ID}"

COMPARE_SUBMIT_OUTPUT="$(sbatch --dependency=afterok:${RGCN_JOB_ID}:${GCN_JOB_ID} "${SCRIPT_DIR}/job_ablation_compare.slurm")"
COMPARE_JOB_ID="$(echo "${COMPARE_SUBMIT_OUTPUT}" | awk '{print $4}')"

echo "Comparison job submitted: ${COMPARE_JOB_ID} (afterok:${RGCN_JOB_ID}:${GCN_JOB_ID})"
