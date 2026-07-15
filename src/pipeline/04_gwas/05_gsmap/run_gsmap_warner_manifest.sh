#!/usr/bin/env bash
: "${HOCA_DATA:=data}"

set -euo pipefail

LEVEL="${1:-fine}"
TRAITS="${TRAITS:-glide_dfss_eur}"
BASE="${HOCA_DATA}/scDRS/analyses/gsmap_warner_salivary_dfss"
MANIFEST="$BASE/inputs/spatial_manifest/warner_gsmap_manifest.ready.tsv"
FAILED=0

if [[ "$LEVEL" != "coarse" && "$LEVEL" != "fine" ]]; then
  echo "Usage: $0 [coarse|fine]" >&2
  exit 1
fi

while read -r SAMPLE_NAME; do
  [[ -n "$SAMPLE_NAME" ]] || continue
  for TRAIT in $TRAITS; do
    echo "[$(date)] Starting $SAMPLE_NAME $LEVEL $TRAIT"
    if bash "$BASE/scripts/run_gsmap_warner_per_sample.sh" "$SAMPLE_NAME" "$LEVEL" "$TRAIT" \
      > "$BASE/logs/gsmap.${SAMPLE_NAME}.${LEVEL}.${TRAIT}.$(date +%Y%m%d_%H%M%S).log" 2>&1; then
      echo "[$(date)] Finished $SAMPLE_NAME $LEVEL $TRAIT"
    else
      FAILED=$((FAILED + 1))
      echo "[$(date)] FAILED $SAMPLE_NAME $LEVEL $TRAIT"
    fi
  done
done < <(tail -n +2 "$MANIFEST" | cut -f1)

if [[ "$FAILED" -gt 0 ]]; then
  echo "[$(date)] Completed with $FAILED failed sample/trait runs." >&2
  exit 1
fi
