"""Read the complete shared raw extract once; retain the frozen CA primary cohort.
Never select securities using future outcomes or today's primary-security flag.
"""

import json
import time
from pathlib import Path

import pandas as pd

P = Path("data/ca/11")
ROOT = P.parents[1]
SOURCE = ROOT / "us/raw_slim/compustat_security_daily_1996_2021_full.csv.gz"
COLS = "gvkey datadate iid tpci curcdd exchg prccd prchd prcld cshoc cshtrd ajexdi trfd prcstd".split()


def main():
    out = P / "daily_parts"
    out.mkdir(exist_ok=True)
    meta = pd.read_csv(P.parent / "cohort/test_meta.csv.gz")
    ids = set(meta.loc[meta.primary_2011_2020.eq(1), "gvkey"])
    signature = {
        "path": str(SOURCE),
        "size": SOURCE.stat().st_size,
        "mtime_ns": SOURCE.stat().st_mtime_ns,
        "issuers": sorted(map(int, ids)),
        "columns": COLS,
    }
    marker = P / "extraction_complete.json"
    if marker.exists():
        old = json.loads(marker.read_text())
        if old["signature"] != signature:
            raise ValueError("Source/cohort changed")
        print("Reusing complete extraction", old["kept_rows"], flush=True)
        return
    total = kept = 0
    t = time.time()
    for i, d in enumerate(
        pd.read_csv(
            SOURCE,
            usecols=COLS,
            dtype={c: str for c in COLS[:6] + ["prcstd"]},
            chunksize=500000,
            low_memory=False,
        )
    ):
        total += len(d)
        g = pd.to_numeric(d.gvkey, errors="coerce")
        d = d[g.isin(ids) & d.datadate.le("2020-12-31")].copy()
        if len(d):
            d["gvkey"] = pd.to_numeric(d.gvkey).astype("int64")
            d.to_parquet(out / f"part_{i:04d}.parquet", index=False)
            kept += len(d)
        if i % 20 == 0:
            print(
                "READ",
                total,
                "KEPT",
                kept,
                "MIN",
                round((time.time() - t) / 60, 1),
                flush=True,
            )
    marker.write_text(
        json.dumps(
            {
                "signature": signature,
                "source_rows": total,
                "kept_rows": kept,
                "minutes": (time.time() - t) / 60,
            },
            indent=2,
        )
    )
    print("EXTRACT COMPLETE", total, kept, flush=True)


if __name__ == "__main__":
    main()
