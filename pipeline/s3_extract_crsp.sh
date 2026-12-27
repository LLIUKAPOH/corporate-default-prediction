#!/usr/bin/env bash

# a = CRSP 1986-06..2013-12 (crsp_daily_1962_2013), b = CRSP 2014..2021-01 (crsp_daily_2014_2025_hl)
set -euo pipefail
RAW=${KR_RAW:-data/raw}; ROOT=${KR_ROOT:-data/us}; WORK=${KR_WORK:-$ROOT/work}
mkdir -p "$WORK/crsp_parts"; P="$ROOT/data/permnos.txt"; PART=${1:-ab}
if [[ $PART == *a* ]]; then
gzip -dc "$RAW/crsp_daily_1962_2013.csv.gz" | mawk -F, -v P="$P" -v D="$WORK/crsp_parts" '
BEGIN{while((getline l < P)>0) keep[l]=1}
NR>1 && ($1 in keep) && $6>="1986-06-01" {k=$1%16; print $1","$6","$8","$10","$13","$16","$18","$19","$20","$21","$27 | ("zstd -q -1 -f -o " D "/a" k ".zst")}'
fi
if [[ $PART == *b* ]]; then
gzip -dc "$RAW/crsp_daily_2014_2025_hl.csv.gz" | mawk -F, -v P="$P" -v D="$WORK/crsp_parts" '
BEGIN{while((getline l < P)>0) keep[l]=1}
NR>1 && ($1 in keep) && $11<="2021-01-31" {k=$1%16; print $1","$11","$12","$13","$14","$15","$17","$18",,," | ("zstd -q -1 -f -o " D "/b" k ".zst")}'
fi
ls -la "$WORK/crsp_parts" | head -40
