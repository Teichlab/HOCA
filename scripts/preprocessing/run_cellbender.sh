#!/usr/bin/env bash
# CellBender ambient-RNA removal from unfiltered STARsolo count matrices.
# Usage: run_cellbender.sh <sample_sheet.tsv> (first column: sample_id)

set -euo pipefail

SAMPLE_SHEET="${1:?usage: run_cellbender.sh <sample_sheet.tsv>}"
CELLBENDER="${CELLBENDER:-cellbender}"
STARROOT="${STARROOT:-starsolo}"
OUTROOT="${OUTROOT:-cellbender}"
EPOCHS="${EPOCHS:-150}"
FPR="${FPR:-0.01}"
CUDA_FLAG="${CUDA_FLAG:---cuda}"

mkdir -p "$OUTROOT" logs

tail -n +2 "$SAMPLE_SHEET" | while IFS=$'\t' read -r SAMPLE _rest; do
  RAW_DIR="$STARROOT/${SAMPLE}/Solo.out/Gene/raw"
  FILTERED_DIR="$STARROOT/${SAMPLE}/Solo.out/Gene/filtered"
  OUT="$OUTROOT/${SAMPLE}_output.h5"
  CKPT="$OUTROOT/${SAMPLE}_ckpt.tar.gz"
  if [[ -s "${OUT%.h5}_filtered.h5" || -s "$OUT" ]]; then
    continue
  fi
  if [[ ! -d "$RAW_DIR" ]]; then
    echo "Missing STARsolo raw matrix: $RAW_DIR" >&2
    exit 1
  fi

  CB_INPUT="$OUTROOT/${SAMPLE}_input"
  RAW_ABS=$(cd "$RAW_DIR" && pwd)
  mkdir -p "$CB_INPUT"
  ln -sf "$RAW_ABS/matrix.mtx" "$CB_INPUT/matrix.mtx"
  ln -sf "$RAW_ABS/barcodes.tsv" "$CB_INPUT/barcodes.tsv"
  awk -F'\t' 'BEGIN{OFS="\t"} {print $1, $2}' "$RAW_ABS/features.tsv" > "$CB_INPUT/genes.tsv"

  EXPECTED=3000
  if [[ -s "$FILTERED_DIR/barcodes.tsv" ]]; then
    EXPECTED=$(wc -l < "$FILTERED_DIR/barcodes.tsv")
  elif [[ -s "$FILTERED_DIR/barcodes.tsv.gz" ]]; then
    EXPECTED=$(gzip -cd "$FILTERED_DIR/barcodes.tsv.gz" | wc -l)
  fi
  TOTAL=$(( EXPECTED * 4 ))
  (( TOTAL < 20000 )) && TOTAL=20000
  (( TOTAL > 60000 )) && TOTAL=60000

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
