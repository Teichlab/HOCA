#!/bin/bash
#SBATCH -J glide2gs
#SBATCH -p icelake
#SBATCH -N 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o %x.%j.out
#SBATCH -e %x.%j.err
: "${HOCA_DATA:=data}"
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"


set -euo pipefail
cd ${HOCA_DATA}/scDRS

BASE="${HOCA_DATA}/scDRS"
DATA_ROOT="$BASE/glide_ukb"
MANIFEST="$BASE/glide_ukb_traits_manifest.tsv"
MAGMA_DIR="${HOCA_DATA}/resources/magma_grch37"
OUTDIR="$BASE/magma_run_glide_ukb"
MERGED_GENE_PVAL="$OUTDIR/merged/glide_ukb_traits_manifest.gene.pval.tsv"
GLIDE_UKB_GS="$BASE/glide_ukb_traits.gs"

mkdir -p "$BASE/logs" "$OUTDIR"

echo "[$(date)] running MAGMA text batch for GLIDE/UKB traits"
mamba run -n scdrs python "$SRC/01_magma/run_magma_text_batch.py" \
  --manifest "$MANIFEST" \
  --data-root "$DATA_ROOT" \
  --magma-dir "$MAGMA_DIR" \
  --outdir "$OUTDIR" \
  --only-use-in-scdrs

echo "[$(date)] converting merged gene p-values to scDRS gs"
mamba run -n scdrs scdrs munge-gs \
  --pval-file "$MERGED_GENE_PVAL" \
  --weight uniform \
  --n-max 1000 \
  --out-file "$GLIDE_UKB_GS"

echo "[$(date)] finished GLIDE/UKB gs"
