#!/usr/bin/env bash
: "${HOCA_DATA:=data}"

set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "Usage: $0 SAMPLE_NAME [coarse|fine] glide_dfss_eur" >&2
  exit 1
fi

SAMPLE_NAME="$1"
LEVEL="$2"
TRAIT="$3"

BASE="${HOCA_DATA}/scDRS/analyses/gsmap_warner_salivary_dfss"
MANIFEST="$BASE/inputs/spatial_manifest/warner_gsmap_manifest.ready.tsv"
RESOURCE_DIR="$BASE/resources/gsMap_resource"
SUMSTATS="$BASE/inputs/gwas/${TRAIT}.gsmap.sumstats.gz"
GSMAP_BIN="${GSMAP_BIN:-${HOCA_DATA}/software/envs/gsmap/bin/gsmap}"
MAX_PROCESSES="${MAX_PROCESSES:-8}"
NUM_NEIGHBOUR="${NUM_NEIGHBOUR:-10}"
NUM_NEIGHBOUR_SPATIAL="${NUM_NEIGHBOUR_SPATIAL:-21}"
N_COMPS="${N_COMPS:-50}"
MIN_OBS="${MIN_OBS:-100}"

if [[ "$LEVEL" != "coarse" && "$LEVEL" != "fine" ]]; then
  echo "LEVEL must be coarse or fine" >&2
  exit 1
fi
if [[ "$TRAIT" != "glide_dfss_eur" ]]; then
  echo "Unsupported trait: $TRAIT" >&2
  exit 1
fi
if [[ ! -s "$MANIFEST" || ! -d "$RESOURCE_DIR" || ! -s "$SUMSTATS" ]]; then
  echo "Missing manifest/resource/sumstats" >&2
  exit 1
fi

ROW=$(awk -F'\t' -v sample="$SAMPLE_NAME" 'NR == 1 { for (i=1; i<=NF; i++) h[$i]=i; next } $h["sample_name"] == sample { print; found=1; exit } END { if (!found) exit 2 }' "$MANIFEST") || {
  echo "Sample not found in manifest: $SAMPLE_NAME" >&2
  exit 1
}

H5AD=$(awk -F'\t' -v row="$ROW" 'BEGIN { split(row, a, "\t"); print a[13] }')
if [[ "$LEVEL" == "coarse" ]]; then
  ANNOTATION=$(awk -F'\t' -v row="$ROW" 'BEGIN { split(row, a, "\t"); print a[14] }')
else
  ANNOTATION=$(awk -F'\t' -v row="$ROW" 'BEGIN { split(row, a, "\t"); print a[15] }')
fi
DATA_LAYER=$(awk -F'\t' -v row="$ROW" 'BEGIN { split(row, a, "\t"); print a[16] }')
N_OBS_PROCESSED=$(awk -F'\t' -v row="$ROW" 'BEGIN { split(row, a, "\t"); print a[18] }')

LATENT_WORKDIR="$BASE/results/latent/${SAMPLE_NAME}/${LEVEL}"
LATENT_H5AD="$LATENT_WORKDIR/$SAMPLE_NAME/find_latent_representations/${SAMPLE_NAME}_add_latent.h5ad"
WORKDIR="$BASE/results/quick_mode/${SAMPLE_NAME}/${LEVEL}/${TRAIT}"
mkdir -p "$WORKDIR" "$BASE/logs"
CAUCHY_OUT="$WORKDIR/$SAMPLE_NAME/cauchy_combination/${SAMPLE_NAME}_${TRAIT}.Cauchy.csv.gz"
SKIP_OUT="$WORKDIR/$SAMPLE_NAME.SKIPPED.txt"

if [[ "$N_OBS_PROCESSED" =~ ^[0-9]+$ && "$N_OBS_PROCESSED" -lt "$MIN_OBS" ]]; then
  {
    echo "sample_name=$SAMPLE_NAME"
    echo "level=$LEVEL"
    echo "trait=$TRAIT"
    echo "n_obs_processed=$N_OBS_PROCESSED"
    echo "min_obs=$MIN_OBS"
    echo "reason=too_few_annotated_spots_for_stable_gsmap_latent_preprocessing"
    echo "timestamp=$(date)"
  } > "$SKIP_OUT"
  echo "[$(date)] Skipping $SAMPLE_NAME $LEVEL $TRAIT: n_obs_processed=$N_OBS_PROCESSED < MIN_OBS=$MIN_OBS"
  echo "$SKIP_OUT"
  exit 0
fi

if [[ "${FORCE_RERUN:-0}" != "1" && -s "$CAUCHY_OUT" ]]; then
  echo "[$(date)] Existing numeric gsMap result found; skipping."
  echo "$CAUCHY_OUT"
  exit 0
fi

export PYTHONNOUSERSITE=1
export TQDM_DISABLE="${TQDM_DISABLE:-1}"

echo "[$(date)] Running gsMap Warner"
echo "sample_name=$SAMPLE_NAME"
echo "level=$LEVEL"
echo "trait=$TRAIT"
echo "hdf5_path=$H5AD"
echo "annotation=$ANNOTATION"
echo "data_layer=$DATA_LAYER"
echo "latent_workdir=$LATENT_WORKDIR"
echo "latent_h5ad=$LATENT_H5AD"
echo "workdir=$WORKDIR"
echo "max_processes=$MAX_PROCESSES"
echo "num_neighbour=$NUM_NEIGHBOUR"
echo "num_neighbour_spatial=$NUM_NEIGHBOUR_SPATIAL"
echo "n_comps=$N_COMPS"
echo "n_obs_processed=$N_OBS_PROCESSED"
echo "min_obs=$MIN_OBS"

if [[ "${FORCE_LATENT_RERUN:-0}" == "1" || ! -s "$LATENT_H5AD" ]]; then
  echo "[$(date)] Precomputing gsMap latent representation with n_comps=$N_COMPS"
  "$GSMAP_BIN" run_find_latent_representations \
    --workdir "$LATENT_WORKDIR" \
    --sample_name "$SAMPLE_NAME" \
    --input_hdf5_path "$H5AD" \
    --annotation "$ANNOTATION" \
    --data_layer "$DATA_LAYER" \
    --n_neighbors "$NUM_NEIGHBOUR" \
    --n_comps "$N_COMPS"
else
  echo "[$(date)] Existing latent representation found; reusing."
fi

set +e
"$GSMAP_BIN" quick_mode \
  --workdir "$WORKDIR" \
  --sample_name "$SAMPLE_NAME" \
  --gsMap_resource_dir "$RESOURCE_DIR" \
  --hdf5_path "$LATENT_H5AD" \
  --annotation "$ANNOTATION" \
  --data_layer "$DATA_LAYER" \
  --trait_name "$TRAIT" \
  --sumstats_file "$SUMSTATS" \
  --latent_representation "latent_GVAE" \
  --num_neighbour "$NUM_NEIGHBOUR" \
  --num_neighbour_spatial "$NUM_NEIGHBOUR_SPATIAL" \
  --max_processes "$MAX_PROCESSES"
STATUS=$?
set -e

# The Cauchy combination table is the numeric output the downstream steps read; gsMap's
# final HTML/PNG report is not. Accept the run once that table is on disk.
if [[ "$STATUS" -ne 0 && -s "$CAUCHY_OUT" ]]; then
  echo "[$(date)] gsMap exited $STATUS after writing $CAUCHY_OUT; keeping the numeric results."
  exit 0
fi

exit "$STATUS"
