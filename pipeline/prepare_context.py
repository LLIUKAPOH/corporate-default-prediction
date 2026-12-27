import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("data")
OUT = Path("data/09")
D = OUT / "foundation_12m_inputs"
D.mkdir(parents=True, exist_ok=True)
CA = ROOT / "ca/cohort"
features = json.loads((CA / "feature_order.json").read_text())
archive = Path("data/07a.zip")
panel = pd.read_csv(
    ROOT / "us/processed/panel.csv.gz",
    usecols=["gvkey", "datadate", "ts", "next_default_date", "y_12m"] + features,
    dtype={"gvkey": str},
    parse_dates=["datadate", "ts", "next_default_date"],
)
f = pd.read_csv(
    ROOT / "us/processed/fund_panel.csv.gz",
    usecols=["gvkey", "datadate", "ts", "rdq_imputed"],
    dtype={"gvkey": str},
    parse_dates=["datadate", "ts"],
).sort_values(["gvkey", "datadate"])
g = f.groupby("gvkey")
dates = pd.concat([g.ts.shift(k) for k in range(5)], axis=1)
imputed = pd.concat([g.rdq_imputed.shift(k) for k in range(5)], axis=1)
f["source_dates_verified"] = dates.notna().all(axis=1) & imputed.eq(0).all(axis=1)
f["feature_available_at"] = dates.max(axis=1)
panel = panel.merge(
    f[["gvkey", "datadate", "feature_available_at", "source_dates_verified"]],
    on=["gvkey", "datadate"],
    validate="one_to_one",
)
last = panel.groupby("gvkey").ts.max().clip(upper=pd.Timestamp("2023-12-31"))
flow = {}
frames = {}
with zipfile.ZipFile(archive) as z:
    for split in ["train", "val", "test"]:
        m = pd.read_csv(
            io.BytesIO(z.read(split + "_sample.csv.gz")),
            compression="gzip",
            dtype={"gvkey": str},
            parse_dates=["datadate", "ts"],
        )
        r = m[["gvkey", "datadate", "ts", "y_12m"]].merge(
            panel, on=["gvkey", "datadate", "ts", "y_12m"], validate="one_to_one"
        )
        assert len(r) == len(m)
        r["horizon_end"] = r.ts + pd.Timedelta(days=12 * 30.4375)
        r["observation_end"] = r.gvkey.map(last)
        r["observation_end"] = (
            pd.concat([r.observation_end, r.next_default_date], axis=1)
            .max(axis=1)
            .clip(upper=pd.Timestamp("2023-12-31"))
        )
        expected = (
            r.next_default_date.notna()
            & r.next_default_date.gt(r.ts)
            & r.next_default_date.le(r.horizon_end)
        )
        expected = (
            r.next_default_date.notna()
            & ((r.next_default_date - r.ts).dt.days / 30.4375 <= 12)
            & r.next_default_date.gt(r.ts)
        )
        assert np.array_equal(expected.astype(int), r.y_12m)
        keep = (
            r.source_dates_verified
            & r.feature_available_at.le(r.ts)
            & r.datadate.le(r.ts)
        )
        keep &= r.y_12m.eq(1) | r.horizon_end.le(r.observation_end)
        flow[split] = {
            "original": len(r),
            "retained": int(keep.sum()),
            "removed_unverified_availability_or_followup": int((~keep).sum()),
        }
        r = r[keep].copy()
        r["row_id"] = (
            r.gvkey
            + "|"
            + r.datadate.dt.strftime("%Y-%m-%d")
            + "|"
            + r.ts.dt.strftime("%Y-%m-%d")
        )
        r["y"] = r.y_12m.astype("int8")
        r["market"] = "US"
        r["split"] = split
        assert not r.row_id.duplicated().any() and r.y.nunique() == 2
        r.to_csv(D / f"us_{split}.csv.gz", index=False)
        frames[split] = r
ca = pd.read_csv(
    CA / "test_tabular_28_raw.csv.gz",
    dtype={"gvkey": str},
    parse_dates=["ts", "horizon_end", "event_date", "censor_date"],
)
ca = ca[ca.primary_2011_2020.eq(1)].copy()
ca["y"] = ca.y_ccaa_12m.astype("int8")
ca["market"] = "CA"
ca["split"] = "test"
assert not set(ca.gvkey) & set(panel.gvkey) or not set(ca.gvkey) & set(
    pd.concat(list(frames.values())).gvkey
)
us_study = pd.read_csv(CA / "us_study_issuer_inventory.csv", dtype=str)
assert not set(ca.gvkey) & set(us_study.gvkey)
ca.to_csv(D / "ca_test.csv.gz", index=False)
assert frames["train"].horizon_end.max() < frames["val"].ts.min()
assert frames["val"].horizon_end.max() < frames["test"].ts.min()
assert frames["train"].horizon_end.max() < ca.ts.min()
for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
    assert not set(frames[a].row_id) & set(frames[b].row_id)
manifest = {
    "features": features,
    "US_split": "existing 07a temporal split; additional strict publication/follow-up filtering",
    "flow": flow,
    "ca_rows": len(ca),
    "ca_positive_rows": int(ca.y.sum()),
    "ca_event_firms": int(ca.loc[ca.y.eq(1), "gvkey"].nunique()),
    "US_firms_may_repeat_across_temporal_splits": True,
    "CA_US_issuer_overlap": 0,
    "limitations": [
        "Single financial vintage: historical revisions cannot be excluded.",
        "US legacy outcome-dependent paper sampling and broad default labels retained; test already inspected.",
        "CA CCAA is narrower than US default; registry entity matching and censoring imperfect.",
        "Current-quarter features, not old 12-quarter history; compare only matched new baselines.",
        "Observability filters change the US cohort: do not compare AUC directly with old runs.",
        "Negative follow-up is accounting-observation based, not a credit-registry certification.",
    ],
    "files": {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in D.glob("*.csv.gz")
    },
}
(D / "input_manifest.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2)
)
with zipfile.ZipFile(OUT / "foundation_12m_inputs.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in D.iterdir():
        z.write(p, p.name)
print(json.dumps(manifest, indent=2, ensure_ascii=False))
