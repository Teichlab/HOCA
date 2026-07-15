#!/usr/bin/env bash
# HOCA preprocessing — STARsolo alignment, barcode/UMI calling and gene quantification.
#
# Public datasets with available raw sequencing were reprocessed through a unified
# pipeline (Methods, "Public dataset collection and preprocessing"):
#   raw reads (SRA archives / 10x BAM / paired-end FASTQ) -> FASTQ
#     -> STARsolo (STAR 2.7.10a) for alignment, cell-barcode + UMI identification
#        and gene quantification, against the human reference refdata-gex-GRCh38-2020-A.
# Datasets released only as processed count matrices were imported and standardized
# directly (gene names, barcodes, sample labels, metadata) with no re-alignment.
#
# Input: a tab-separated sample sheet (one 10x library per row):
#     sample_id    fastq_R1    fastq_R2
# where R1 carries the cell barcode + UMI and R2 carries the cDNA read.
#
# The public libraries span several 10x chemistries, so the barcode/UMI layout and
# the matching barcode whitelist are resolved per sample from the R1 read length
# rather than fixed for the whole cohort (see chemistry_from_r1 below). The raw,
# unfiltered STARsolo matrix is the input to the next step (CellBender); the
# EmptyDrops_CR called-cell count is used only to seed CellBender's expected-cells.
# Empty-droplet and low-quality cell filtering of the data is done downstream
# (CellBender ambient removal and scAutoQC).

set -euo pipefail

SAMPLE_SHEET="${1:?usage: run_starsolo.sh <sample_sheet.tsv>}"
STAR="${STAR:-STAR}"                                   # STAR 2.7.10a
GENOME_DIR="${GENOME_DIR:-refs/STAR_GRCh38_2020A}"     # STAR index built from refdata-gex-GRCh38-2020-A
WHITELIST_DIR="${WHITELIST_DIR:-refs/whitelists}"      # 10x barcode whitelists shipped with Cell Ranger
THREADS="${THREADS:-24}"
OUTROOT="${OUTROOT:-starsolo}"

# Length of the first read in a gzipped FASTQ. Read from a process substitution
# rather than a `zcat | head` pipeline: head would close the pipe early, and under
# `pipefail` zcat's SIGPIPE would take the whole script down.
r1_read_length() {
  local line
  { read -r _; read -r line; } < <(zcat "$1")
  printf '%s' "${#line}"
}

# 10x barcode/UMI layout, keyed by R1 read length.
#   26 bp -> 16 bp CB + 10 bp UMI   (3' v2, 5' v1/v2)   whitelist 737K-august-2016
#   28 bp -> 16 bp CB + 12 bp UMI   (3' v3, v3.1)       whitelist 3M-february-2018
chemistry_from_r1() {
  local r1_len=$1
  case "$r1_len" in
    26) echo "16 10 737K-august-2016.txt" ;;
    28) echo "16 12 3M-february-2018.txt" ;;
    *)  echo "unsupported R1 read length: ${r1_len} bp" >&2; return 1 ;;
  esac
}

mkdir -p "$OUTROOT" logs

tail -n +2 "$SAMPLE_SHEET" | while IFS=$'\t' read -r SAMPLE R1 R2 _rest; do
  OUT="$OUTROOT/${SAMPLE}/"
  if ls "$OUT"Solo.out/Gene/raw/matrix.mtx* >/dev/null 2>&1; then
    echo "[skip] STARsolo output already exists for ${SAMPLE}"
    continue
  fi
  mkdir -p "$OUT"

  R1_LEN=$(r1_read_length "$R1")
  read -r CB_LEN UMI_LEN WHITELIST < <(chemistry_from_r1 "$R1_LEN")
  echo "[STARsolo] ${SAMPLE}  (R1 ${R1_LEN} bp -> CB ${CB_LEN} + UMI ${UMI_LEN}, ${WHITELIST})"

  "$STAR" \
    --runThreadN "$THREADS" \
    --genomeDir "$GENOME_DIR" \
    --readFilesIn "$R2" "$R1" \
    --readFilesCommand zcat \
    --soloType CB_UMI_Simple \
    --soloCBwhitelist "${WHITELIST_DIR}/${WHITELIST}" \
    --soloCBstart 1 --soloCBlen "$CB_LEN" \
    --soloUMIstart $((CB_LEN + 1)) --soloUMIlen "$UMI_LEN" \
    --soloCBmatchWLtype 1MM_multi_pseudocounts \
    --soloUMIdedup 1MM_Directional \
    --soloUMIfiltering MultiGeneUMI \
    --soloCellFilter EmptyDrops_CR \
    --soloFeatures Gene \
    --outSAMtype None \
    --outFileNamePrefix "$OUT" \
    2>&1 | tee "logs/${SAMPLE}.STARsolo.log"
done

echo "[ok] STARsolo alignment and quantification complete."
