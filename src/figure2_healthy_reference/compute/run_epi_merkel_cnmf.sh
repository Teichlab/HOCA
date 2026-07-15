#!/usr/bin/env bash
: "${HOCA_DATA:=data}"

set -euo pipefail

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

ROOT="${HOCA_DATA}/merkel_all_gene_ranked_factor"
CNMF="${HOCA_DATA}/software/envs/cnmf_1.7.1/bin/cnmf"
NAME="epi_merkel_cnmf"
COUNTS="${ROOT}/inputs/clean_epi_balanced_counts.h5ad"
GENES="${ROOT}/inputs/clean_epi_balanced_cnmf_genes.txt"
OUT="${ROOT}/official_cnmf"
LOG="${ROOT}/logs"
WORKERS="${WORKERS:-4}"

mkdir -p "${OUT}" "${LOG}/factorize"

"${CNMF}" prepare \
  --output-dir "${OUT}" \
  --name "${NAME}" \
  --counts "${COUNTS}" \
  --genes-file "${GENES}" \
  -k 12 \
  --n-iter 30 \
  --seed 19 \
  --max-nmf-iter 700 \
  --beta-loss frobenius \
  --init random \
  > "${LOG}/prepare.log" 2>&1

for worker in $(seq 0 $((WORKERS - 1))); do
  "${CNMF}" factorize \
    --output-dir "${OUT}" \
    --name "${NAME}" \
    --total-workers "${WORKERS}" \
    --worker-index "${worker}" \
    --skip-completed-runs \
    > "${LOG}/factorize/worker_${worker}.log" 2>&1 &
done
wait

"${CNMF}" combine \
  --output-dir "${OUT}" \
  --name "${NAME}" \
  -k 12 \
  > "${LOG}/combine.log" 2>&1

"${CNMF}" consensus \
  --output-dir "${OUT}" \
  --name "${NAME}" \
  -k 12 \
  --local-density-threshold 0.5 \
  --local-neighborhood-size 0.30 \
  --show-clustering \
  > "${LOG}/consensus.log" 2>&1

"${CNMF}" k_selection_plot \
  --output-dir "${OUT}" \
  --name "${NAME}" \
  > "${LOG}/k_selection_plot.log" 2>&1
