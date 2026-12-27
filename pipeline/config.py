"""US panel settings."""

import os

RAW = os.environ.get("KR_RAW", "data/raw")
ROOT = os.environ.get("KR_ROOT", "data/us")
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "processed")
os.makedirs(OUT, exist_ok=True)
SAMPLE_START, SAMPLE_END = ("1990-01-01", "2020-12-31")
HIST_START = "1987-01-01"
MAX_MCAP = 10000.0
MIN_HIST_Q = 12
REPEAT_GAP_YEARS = 5
HORIZONS_M = [3, 6, 9, 12, 24, 36]
SPLIT = (0.6, 0.2, 0.2)
SEED = 42
RDQ_FALLBACK_DAYS = 45
