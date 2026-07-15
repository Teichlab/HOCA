#!/usr/bin/env bash
# HOCA preprocessing — CellBender ambient-RNA / empty-droplet removal.
#
# Second preprocessing step (Methods, "Public dataset collection and preprocessing"):
#   STARsolo raw count matrix  ->  CellBender remove-background  ->  denoised matrix
# CellBender (v0.3.2) removes ambient RNA and systematic background from the raw,
# unfiltered STARsolo gene-count matrix of each 10x library before quality control.
# The denoised CellBender output is the input to the next step (scAutoQC).
#
# Input: the STARsolo output tree from run_starsolo.sh (one library per sample_id),
# plus a sample sheet listing the libraries (first column = sample_id):
#     sample_id
# For each library, --expected-cells is taken from the STARsolo (EmptyDrops_CR)
# called-cell count and --total-droplets-included is set to a few-fold larger window
# so CellBender sees enough empty droplets to model the ambient profile.

set -euo pipefail

SAMPLE_SHEET="${1:?usage: run_cellbender.sh <sample_sheet.tsv>}"
CELLBENDER="${CELLBENDER:-cellbender}"          # CellBender 0.3.2
STARROOT="${STARROOT:-starsolo}"                # STARsolo output tree (run_starsolo.sh)
OUTROOT="${OUTROOT:-cellbender}"
EPOCHS="${EPOCHS:-150}"
FPR="${FPR:-0.01}"
CUDA_FLAG="${CUDA_FLAG:---cuda}"                # set to empty for CPU-only runs

mkdir -p "$OUTROOT" logs

tail -n +2 "$SAMPLE_SHEET" | while IFS=$'\t' read -r SAMPLE _rest; do
  RAW_DIR="$STARROOT/${SAMPLE}/Solo.out/Gene/raw"
  FILTERED_DIR="$STARROOT/${SAMPLE}/Solo.out/Gene/filtered"
  OUT="$OUTROOT/${SAMPLE}_output.h5"
  CKPT="$OUTROOT/${SAMPLE}_ckpt.tar.gz"
  if [[ -s "${OUT%.h5}_filtered.h5" || -s "$OUT" ]]; then
    echo "[skip] CellBender output already exists for ${SAMPLE}"
    continue
  fi
  if [[ ! -d "$RAW_DIR" ]]; then
    echo "[missing] STARsolo raw matrix not found: $RAW_DIR" >&2
    exit 1
  fi

  # CellBender expects matrix.mtx / barcodes.tsv / genes.tsv; STARsolo writes
  # features.tsv, so stage a CellBender-format input directory.
  CB_INPUT="$OUTROOT/${SAMPLE}_input"
  RAW_ABS=$(cd "$RAW_DIR" && pwd)
  mkdir -p "$CB_INPUT"
  ln -sf "$RAW_ABS/matrix.mtx" "$CB_INPUT/matrix.mtx"
  ln -sf "$RAW_ABS/barcodes.tsv" "$CB_INPUT/barcodes.tsv"
  awk -F'\t' 'BEGIN{OFS="\t"} {print $1, $2}' "$RAW_ABS/features.tsv" > "$CB_INPUT/genes.tsv"

  # --expected-cells = STARsolo called-cell count; --total-droplets-included is a
  # few-fold larger window, bounded to a sensible range.
  EXPECTED=3000
  if [[ -s "$FILTERED_DIR/barcodes.tsv" ]]; then
    EXPECTED=$(wc -l < "$FILTERED_DIR/barcodes.tsv")
  elif [[ -s "$FILTERED_DIR/barcodes.tsv.gz" ]]; then
    EXPECTED=$(gzip -cd "$FILTERED_DIR/barcodes.tsv.gz" | wc -l)
  fi
  TOTAL=$(( EXPECTED * 4 ))
  (( TOTAL < 20000 )) && TOTAL=20000
  (( TOTAL > 60000 )) && TOTAL=60000

  echo "[CellBender] ${SAMPLE} expected-cells=${EXPECTED} total-droplets=${TOTAL}"
  "$CELLBENDER" remove-background \
    --input "$CB_INPUT" \
    --output "$OUT" \
    --expected-cells "$EXPECTED" \
    --total-droplets-included "$TOTAL" \
    --fpr "$FPR" \
    --epochs "$EPOCHS" \
    --checkpoint-mins 999999 \
    --checkpoint "$CKPT" \
    $CUDA_FLAG \
    2>&1 | tee "logs/${SAMPLE}.cellbender.log"
done

echo "[ok] CellBender ambient-RNA removal complete."
