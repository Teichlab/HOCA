#!/bin/bash
#SBATCH -J oralglide
#SBATCH -p icelake
#SBATCH -N 1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH -t 04:00:00
#SBATCH -o %x.%j.out
#SBATCH -e %x.%j.err
: "${HOCA_DATA:=data}"
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"


set -euo pipefail
cd ${HOCA_DATA}/scDRS

BASE="${HOCA_DATA}/scDRS"
LEFT="$BASE/oral_traits_selected_plus_microbiome.gene.pval.tsv"
RIGHT="$BASE/magma_run_glide_ukb/merged/glide_ukb_traits_manifest.gene.pval.tsv"
OUT="$BASE/oral_traits_plus_glide.gene.pval.tsv"
GS="$BASE/oral_traits_plus_glide.gs"

mamba run -n scdrs python "$SRC/01_magma/run_merge_gene_pval_tables.py" \
  --left "$LEFT" \
  --right "$RIGHT" \
  --out "$OUT" \
  --merge-mode intersection

mamba run -n scdrs scdrs munge-gs \
  --pval-file "$OUT" \
  --weight uniform \
  --n-max 1000 \
  --out-file "$GS"
