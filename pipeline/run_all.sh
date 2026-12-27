#!/usr/bin/env bash

set -euo pipefail
mkdir -p data/us/data data/us/work
export KR_RAW=${KR_RAW:-data/raw} KR_WORK=${KR_WORK:-data/us/work}
python3 -m pipeline.s1_defaults
python3 -m pipeline.s2_fundamentals
bash pipeline/s3_extract_crsp.sh ab
bash pipeline/s3b_extract_secd.sh
python3 -m pipeline.s4_macro
for k in $(seq 0 15); do python3 -m pipeline.s4_market $k; done
python3 -m pipeline.s5_assemble
python3 -m pipeline.s6_paper_sampling
