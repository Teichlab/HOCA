#!/usr/bin/env bash
# STARsolo alignment and quantification (refdata-gex-GRCh38-2020-A).
# Usage: run_starsolo.sh <sample_sheet.tsv> (columns: sample_id, fastq_R1, fastq_R2, cb_len, umi_len, whitelist[, strand])

set -euo pipefail

SAMPLE_SHEET="${1:?usage: run_starsolo.sh <sample_sheet.tsv>}"
STAR="${STAR:-STAR}"
GENOME_DIR="${GENOME_DIR:-refs/STAR_GRCh38_2020A}"
WHITELIST_DIR="${WHITELIST_DIR:-refs/whitelists}"
THREADS="${THREADS:-24}"
OUTROOT="${OUTROOT:-starsolo}"

mkdir -p "$OUTROOT" logs

tail -n +2 "$SAMPLE_SHEET" | while IFS=$'\t' read -r SAMPLE R1 R2 CB_LEN UMI_LEN WHITELIST STRAND _rest; do
  OUT="$OUTROOT/${SAMPLE}/"
  if ls "$OUT"Solo.out/Gene/raw/matrix.mtx* >/dev/null 2>&1; then
    continue
  fi
  mkdir -p "$OUT"

  STRAND="${STRAND:-Forward}"

  "$STAR" \
    --runThreadN "$THREADS" \
    --genomeDir "$GENOME_DIR" \
    --readFilesIn "$R2" "$R1" \
    --readFilesCommand zcat \
    --soloType CB_UMI_Simple \
    --soloCBwhitelist "${WHITELIST_DIR}/${WHITELIST}" \
    --soloCBstart 1 --soloCBlen "$CB_LEN" \
    --soloUMIstart $((CB_LEN + 1)) --soloUMIlen "$UMI_LEN" \
    --soloStrand "$STRAND" \
    --soloCBmatchWLtype 1MM_multi_pseudocounts \
    --soloUMIdedup 1MM_Directional \
    --soloUMIfiltering MultiGeneUMI \
    --soloCellFilter EmptyDrops_CR \
    --soloFeatures Gene \
    --outSAMtype None \
    --outFileNamePrefix "$OUT" \
    2>&1 | tee "logs/${SAMPLE}.STARsolo.log"
done
