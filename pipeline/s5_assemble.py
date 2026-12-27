import glob
import json
import os

import numpy as np
import pandas as pd

from pipeline.config import (
    DATA,
    HORIZONS_M,
    MAX_MCAP,
    MIN_HIST_Q,
    OUT,
    ROOT,
    SAMPLE_END,
    SAMPLE_START,
    SEED,
    SPLIT,
)

WORK = os.environ.get("KR_WORK", os.path.join(ROOT, "work"))
_hdr = pd.read_csv(os.path.join(OUT, "fund_panel.csv.gz"), nrows=0).columns
_ids = {"gvkey", "datadate", "ts", "sic", "tic", "price_src", "permno"}
fp = pd.read_csv(
    os.path.join(OUT, "fund_panel.csv.gz"),
    dtype={
        **{c: np.float32 for c in _hdr if c not in _ids},
        "gvkey": str,
        "sic": str,
        "tic": str,
        "permno": "Int64",
    },
    usecols=[
        c
        for c in _hdr
        if not c.startswith("raw_")
        or c in ["raw_ltq", "raw_mibtq", "raw_cheq", "raw_ni_ltm", "raw_ceqq"]
    ],
    parse_dates=["datadate", "ts"],
)
fcols = [
    c
    for c in fp.columns
    if c
    not in (
        "gvkey",
        "datadate",
        "ts",
        "rdq_imputed",
        "fyearq",
        "fqtr",
        "sic",
        "tic",
        "permno",
        "q_index",
        "has_debt",
        "mcap_cs",
        "us_hq",
        "price_src",
    )
    and (not c.startswith("raw_"))
]
fp[fcols] = fp[fcols].astype(np.float32)
_mh = pd.read_csv(
    sorted(glob.glob(os.path.join(WORK, "market", "market_*.csv")))[0], nrows=0
).columns
mk = pd.concat(
    [
        pd.read_csv(
            f,
            dtype={
                **{
                    c: np.float32
                    for c in _mh
                    if c not in ("gvkey", "datadate", "permno", "last_trade_date")
                },
                "gvkey": str,
            },
            parse_dates=["datadate", "last_trade_date"],
        )
        for f in sorted(glob.glob(os.path.join(WORK, "market", "market_*.csv")))
    ],
    ignore_index=True,
)
mcols = [
    c for c in mk.columns if c not in ("gvkey", "datadate", "permno", "last_trade_date")
]
mk[mcols] = mk[mcols].astype(np.float32)
df = fp.merge(mk.drop(columns="permno"), on=["gvkey", "datadate"], how="left")
del fp, mk
_mta = df.mcap + df.raw_ltq + df.raw_mibtq.fillna(0)
_mta = _mta.where(_mta > 0)
df["cashmta"] = (df.raw_cheq / _mta).astype(np.float32)
df["tlmta"] = (df.raw_ltq / _mta).astype(np.float32)
df["nimta"] = (df.raw_ni_ltm / _mta).astype(np.float32)
_be = df.raw_ceqq + 0.1 * (df.mcap - df.raw_ceqq)
df["mb"] = (df.mcap / _be.clip(lower=1.0)).astype(np.float32)
df = df.drop(columns=[c for c in df.columns if c.startswith("raw_")])
mac = pd.read_csv(os.path.join(DATA, "macro_daily.csv"), parse_dates=["date"])
xcols = [c for c in mac.columns if c.startswith("mkt_")]
mac[xcols] = mac[xcols].astype(np.float32)
df["_asof"] = df.ts - pd.Timedelta(days=1)
df = pd.merge_asof(
    df.sort_values("_asof"),
    mac[["date"] + xcols].sort_values("date"),
    left_on="_asof",
    right_on="date",
    direction="backward",
).drop(columns=["date", "_asof"])
df = df.sort_values(["gvkey", "datadate"]).reset_index(drop=True)
dfl = pd.read_csv(
    os.path.join(OUT, "defaults.csv"),
    dtype={"gvkey": str},
    parse_dates=["default_date"],
)
nxt = (
    pd.merge_asof(
        df[["ts", "gvkey"]].reset_index().sort_values("ts"),
        dfl[["gvkey", "default_date"]].sort_values("default_date"),
        left_on="ts",
        right_on="default_date",
        by="gvkey",
        direction="forward",
        allow_exact_matches=False,
    )
    .set_index("index")
    .sort_index()
)
prv = (
    pd.merge_asof(
        df[["ts", "gvkey"]].reset_index().sort_values("ts"),
        dfl[["gvkey", "default_date"]].sort_values("default_date"),
        left_on="ts",
        right_on="default_date",
        by="gvkey",
        direction="backward",
    )
    .set_index("index")
    .sort_index()
)
df["next_default_date"] = nxt.default_date
df["months_to_default"] = ((nxt.default_date - df.ts).dt.days / 30.4375).astype(
    np.float32
)
post = (df.ts - prv.default_date).dt.days.between(0, 365)
df = df[~post.fillna(False)].reset_index(drop=True)
for h in HORIZONS_M:
    df[f"y_{h}m"] = (df.months_to_default <= h).astype(np.int8)
mcap = df.mcap.fillna(df.mcap_cs)
df["mcap_used"] = mcap.astype(np.float32)
df["ok_period"] = df.ts.between(SAMPLE_START, SAMPLE_END)
df["ok_hist"] = df.q_index >= MIN_HIST_Q - 1
df["ok_mcap"] = mcap.lt(MAX_MCAP)
df["ok_price"] = df.permno.notna() & df.last_trade_date.notna()
df["in_sample"] = df.ok_period & df.ok_hist & df.ok_mcap & df.ok_price
fs = df[df.in_sample].groupby("gvkey").y_36m.max()
rng = np.random.default_rng(SEED)
split = {}
for lab, grp in fs.groupby(fs):
    ids = grp.index.to_numpy()
    rng.shuffle(ids)
    a = int(round(len(ids) * SPLIT[0]))
    b = a + int(round(len(ids) * SPLIT[1]))
    split.update({g: "train" for g in ids[:a]})
    split.update({g: "val" for g in ids[a:b]})
    split.update({g: "test" for g in ids[b:]})
df["split"] = df.gvkey.map(split)
df = df[df.split.notna()].reset_index(drop=True)
ycols = [f"y_{h}m" for h in HORIZONS_M]
idc = [
    "gvkey",
    "permno",
    "tic",
    "sic",
    "datadate",
    "ts",
    "rdq_imputed",
    "fyearq",
    "fqtr",
    "q_index",
    "last_trade_date",
    "split",
    "in_sample",
    "ok_period",
    "ok_hist",
    "ok_mcap",
    "ok_price",
    "has_debt",
    "us_hq",
    "price_src",
    "mcap_used",
    "next_default_date",
    "months_to_default",
]
firm_m = [c for c in mcols]
df = df[idc + ycols + fcols + firm_m + xcols]
for c in ["in_sample", "ok_period", "ok_hist", "ok_mcap", "ok_price"]:
    df[c] = df[c].astype(np.int8)
df.to_csv(
    os.path.join(OUT, "panel.csv.gz"),
    index=False,
    float_format="%.6g",
    date_format="%Y-%m-%d",
    compression={"method": "gzip", "compresslevel": 5},
)
MAI_MKT = [
    "cashmta",
    "tlmta",
    "mb",
    "nimta",
    "exret_12m",
    "log_price",
    "rsize",
    "vol_3m",
]
feat = {
    "fundamental": fcols,
    "mai_market": MAI_MKT,
    "market_firm": firm_m,
    "market_macro": xcols,
    "pricing": ["close_idx", "high_idx", "low_idx"],
    "labels": ycols,
}
json.dump(
    feat, open(os.path.join(OUT, "features.json"), "w"), indent=1, ensure_ascii=False
)
S = df[df.in_sample == 1]
stats = {
    "rows_file": len(df),
    "rows_in_sample": len(S),
    "firms_in_sample": S.gvkey.nunique(),
    "default_events_in_sample": int(
        S[S.y_36m == 1].drop_duplicates(["gvkey", "next_default_date"]).shape[0]
    ),
    "firms_by_split": S.groupby("split").gvkey.nunique().to_dict(),
    "pos_rate_by_split": S.groupby("split")[ycols]
    .mean()
    .round(4)
    .to_dict(orient="index"),
    "n_features": {k: len(v) for k, v in feat.items()},
}
json.dump(stats, open(os.path.join(OUT, "stats.json"), "w"), indent=1, default=str)
print(json.dumps(stats, indent=1, default=str))
