import io
import os
import subprocess
import sys

import numpy as np
import pandas as pd

from pipeline.config import DATA, OUT, ROOT

k = int(sys.argv[1])
WORK = os.environ.get("KR_WORK", os.path.join(ROOT, "work"))
cols = [
    "permno",
    "date",
    "prc",
    "cap",
    "ret",
    "vol",
    "low",
    "high",
    "bid",
    "ask",
    "cumfac",
]
parts = []
for p in ("a", "b", "c"):
    f = os.path.join(WORK, "crsp_parts", f"{p}{k}.zst")
    if os.path.exists(f):
        raw = subprocess.run(["zstd", "-dc", f], capture_output=True, check=True).stdout
        parts.append(
            pd.read_csv(
                io.BytesIO(raw),
                names=cols,
                usecols=cols[:10],
                dtype={"permno": np.int32},
            )
        )
d = pd.concat(parts, ignore_index=True)
del parts
d["date"] = pd.to_datetime(d.date)
for c in cols[2:10]:
    d[c] = pd.to_numeric(d[c], errors="coerce").astype(np.float64)
d = (
    d.sort_values(["permno", "date"])
    .drop_duplicates(["permno", "date"])
    .reset_index(drop=True)
)
d["prc"] = d.prc.abs().where(lambda x: x > 0)
hi = d.high.where(d.high > 0)
lo = d.low.where(d.low > 0)
src = np.where(
    hi.notna() & lo.notna(), 0, np.where(d.bid.notna() & d.ask.notna(), 1, 2)
).astype(np.int8)
hi = hi.fillna(d.ask.abs()).fillna(d.prc)
lo = lo.fillna(d.bid.abs()).fillna(d.prc)
hi = np.maximum(hi, d.prc)
lo = np.minimum(lo, d.prc)
d["hl_src"] = src
mac = pd.read_csv(
    os.path.join(DATA, "macro_daily.csv"), parse_dates=["date"]
).set_index("date")
d = d.join(mac[["_sprtrn", "_vwretd", "_vwtotval"]], on="date")
r = d.ret.fillna(0.0).clip(-0.99, 10)
lr = np.log1p(r)
g = d.permno
cum = lr.groupby(g).cumsum()
idx = np.exp(cum - cum.groupby(g).transform("first"))
d["close_idx"] = idx
d["high_idx"] = hi / d.prc * idx
d["low_idx"] = lo / d.prc * idx


def roll(s, w, f, mp=None):
    return getattr(
        s.groupby(g).rolling(w, min_periods=mp or int(w * 0.8)), f
    )().reset_index(level=0, drop=True)


F = pd.DataFrame({"permno": d.permno, "date": d.date})
mcap = d.cap / 1000.0
F["mcap"] = mcap
F["log_mcap"] = np.log(mcap)
F["log_price"] = np.log(np.minimum(d.prc, 15.0))
F["rsize"] = np.log(d.cap * 1000.0 / (d._vwtotval * 1000.0))
for w, n in ((21, "1m"), (63, "3m"), (126, "6m"), (252, "12m")):
    F[f"ret_{n}"] = roll(lr, w, "sum")
for w, n in ((21, "1m"), (63, "3m"), (252, "12m")):
    F[f"vol_{n}"] = roll(d.ret, w, "std") * np.sqrt(252)
lm = np.log1p(d._sprtrn.fillna(0))
F["exret_3m"] = F.ret_3m - roll(lm, 63, "sum")
F["exret_12m"] = F.ret_12m - roll(lm, 252, "sum")
rm = d._vwretd
cov = roll(d.ret * rm, 252, "mean") - roll(d.ret, 252, "mean") * roll(rm, 252, "mean")
F["beta_12m"] = cov / (roll(rm * rm, 252, "mean") - roll(rm, 252, "mean") ** 2)
dd = idx / roll(idx, 252, "max", 1) - 1
F["maxdd_12m"] = roll(dd, 252, "min", 1)
dv = (d.prc * d.vol).where(lambda x: x > 0)
F["amihud_3m"] = roll(d.ret.abs() / dv * 1000000.0, 63, "mean", 20)
F["turnover_3m"] = roll(d.vol / (d.cap / d.prc * 1000.0), 63, "mean", 20)
F["zero_ret_3m"] = roll((d.ret == 0).astype(float), 63, "mean", 20)
F["hl_spread_3m"] = roll((hi - lo) / d.prc, 63, "mean", 20)
pan = pd.read_csv(
    os.path.join(OUT, "fund_panel.csv.gz"),
    usecols=[
        "gvkey",
        "datadate",
        "ts",
        "permno",
        "raw_atq",
        "raw_ltq",
        "raw_ceqq",
        "raw_cheq",
        "raw_ni_ltm",
        "raw_sale_ltm",
        "raw_debt",
    ],
    dtype={"gvkey": str},
    parse_dates=["datadate", "ts"],
)
pan = pan[pan.permno.notna()]
pan["permno"] = pan.permno.astype(np.int32)
pan = pan[pan.permno % 16 == k].copy()
pan["asof"] = pan.ts - pd.Timedelta(days=1)
pan = pan.sort_values("asof")
F = F.sort_values("date")
M = pd.merge_asof(
    pan,
    F,
    left_on="asof",
    right_on="date",
    by="permno",
    direction="backward",
    tolerance=pd.Timedelta(days=31),
)
mc, lt = (M.mcap, M.raw_ltq)
M["mb"] = M.mcap / M.raw_ceqq.where(M.raw_ceqq > 0)
M["tlmta"] = lt / (lt + mc)
M["nimta"] = M.raw_ni_ltm / (lt + mc)
M["cashmta"] = M.raw_cheq / (lt + mc)
M["mve_tl"] = mc / lt.where(lt > 0)
M["ep"] = M.raw_ni_ltm / mc
M["sale_mcap"] = M.raw_sale_ltm / mc
M["debt_mcap"] = M.raw_debt / mc
M["last_trade_date"] = M.date
keep = (
    ["gvkey", "datadate", "permno", "last_trade_date"]
    + [c for c in F.columns if c not in ("permno", "date")]
    + ["mb", "tlmta", "nimta", "cashmta", "mve_tl", "ep", "sale_mcap", "debt_mcap"]
)
os.makedirs(os.path.join(WORK, "market"), exist_ok=True)
M[keep].to_csv(
    os.path.join(WORK, "market", f"market_{k}.csv"), index=False, float_format="%.6g"
)
lo_d = pd.Timestamp("1988-01-01")
hi_d = pd.Timestamp("2020-12-31")
P = d.loc[
    (d.date >= lo_d) & (d.date <= hi_d) & d.permno.isin(pan.permno.unique()),
    ["permno", "date", "close_idx", "high_idx", "low_idx", "ret", "hl_src"],
]
os.makedirs(os.path.join(OUT, "prices"), exist_ok=True)
P.to_csv(
    os.path.join(OUT, "prices", f"prices_{k:02d}.csv.gz"),
    index=False,
    float_format="%.6g",
    date_format="%Y-%m-%d",
    compression={"method": "gzip", "compresslevel": 4},
)
print(
    f"part {k}: daily {len(d)}, panel rows {len(M)}, matched {M.last_trade_date.notna().mean():.1%}, prices {len(P)}"
)
