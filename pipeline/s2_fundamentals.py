import os

import numpy as np
import pandas as pd

from pipeline.config import DATA, OUT, RAW, RDQ_FALLBACK_DAYS

STOCK = "actq apq atq ceqq cheq chq dlcq dlttq invtq lctq ltq mibtq ppentq pstkq rectq req seqq wcapq cshoq prccq mkvaltq".split()
FLOW = "saleq revtq cogsq niq ibq oiadpq oibdpq piq xintq xsgaq dpq txtq".split()
YTD = "capxy dvy oancfy".split()
ID = "gvkey datadate rdq fyearq fqtr sic loc curcdq indfmt datafmt consol tic conm".split()
df = pd.read_csv(
    os.path.join(RAW, "compustat_quarterly_1987_2023.csv.gz"),
    usecols=ID + STOCK + FLOW + YTD,
    dtype={
        "gvkey": str,
        "sic": str,
        "tic": str,
        "conm": str,
        **{c: np.float32 for c in STOCK + FLOW + YTD},
    },
    low_memory=False,
)
n0 = len(df)
df = df[
    (df.indfmt == "INDL")
    & (df.datafmt == "STD")
    & (df.consol == "C")
    & (df.curcdq == "USD")
]
df["us_hq"] = (df["loc"] == "USA").astype(np.int8)
df = df.drop(columns=["indfmt", "datafmt", "consol", "curcdq", "loc", "conm"])
sic = pd.to_numeric(df.sic, errors="coerce")
df = df[sic.notna() & ~sic.between(6000, 6999)].copy()
df["datadate"] = pd.to_datetime(df.datadate)
df["rdq"] = pd.to_datetime(df.rdq, errors="coerce")
df["_nn"] = df[STOCK + FLOW].notna().sum(axis=1) + df.rdq.notna() * 100
df = df.sort_values(["gvkey", "datadate", "_nn"]).drop_duplicates(
    ["gvkey", "datadate"], keep="last"
)
df = df.sort_values(["gvkey", "datadate"]).reset_index(drop=True)
lag = (df.rdq - df.datadate).dt.days
df["ts"] = df.rdq.where(
    lag.between(0, 180), df.datadate + pd.Timedelta(days=RDQ_FALLBACK_DAYS)
)
df["rdq_imputed"] = (~lag.between(0, 180)).astype(np.int8)
g = df.groupby("gvkey", sort=False)
for c in YTD:
    prev = g[c].shift(1)
    same_fy = g.fyearq.shift(1).eq(df.fyearq) & df.fqtr.gt(1)
    df[c[:-1] + "_q"] = np.where(
        df.fqtr.eq(1), df[c], np.where(same_fy, df[c] - prev, np.nan)
    )
FLOWQ = FLOW + [c[:-1] + "_q" for c in YTD]
d3 = (df.datadate - g.datadate.shift(3)).dt.days
cont4 = d3.between(250, 290)
for c in FLOWQ:
    base = c[:-2] if c.endswith("_q") else c[:-1]
    s = g[c].rolling(4, min_periods=4).sum().reset_index(level=0, drop=True)
    df[base + "_ltm"] = s.where(cont4)
L = lambda c: df[c + "_ltm"]
S = lambda c: df[c]


def div(a, b, pos=True):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ok = b > 0 if pos else b != 0
    return np.where(ok, a / np.where(ok, b, 1), np.nan)


debt = S("dlttq").fillna(0) + S("dlcq").fillna(0)
debt = debt.where(S("dlttq").notna() | S("dlcq").notna())
ni, sale, oiadp, dp = (L("ni"), L("sale"), L("oiadp"), L("dp"))
ebit = (L("pi") + L("xint").fillna(0)).where(L("pi").notna())
g4 = lambda s: (
    s.groupby(df.gvkey)
    .shift(4)
    .where(
        (df.datadate - df.groupby("gvkey").datadate.shift(4)).dt.days.between(340, 390)
    )
)
wcap = S("wcapq").fillna(S("actq") - S("lctq"))
df["chq"] = df["chq"].fillna(df["cheq"])
at, lct, lt = (S("atq"), S("lctq"), S("ltq"))
R = {}
R["actlct"] = div(S("actq"), lct)
R["apsale"] = div(S("apq"), sale)
R["cashat"] = div(S("cheq"), at)
R["chat"] = div(S("chq"), at)
R["chlct"] = div(S("chq"), lct)
R["ebitdp_at"] = div(ebit + dp, at)
R["ebitat"] = div(ebit, at)
R["ebitsale"] = div(ebit, sale)
R["fat"] = div(S("dlcq").fillna(0) + 0.5 * S("dlttq").fillna(0), at)
R["fat"] = np.where(S("dlcq").notna() | S("dlttq").notna(), R["fat"], np.nan)
R["invchinvt"] = div(S("invtq") - g4(S("invtq")), S("invtq"))
R["invtsale"] = div(S("invtq"), sale)
R["lctch_at"] = div(lct - S("chq"), at)
R["lctat"] = div(lct, at)
R["lctlt"] = div(lct, lt)
R["lctsale"] = div(lct, sale)
R["ltat"] = div(lt, at)
R["log_at"] = np.log(at.where(at > 0))
R["log_sale"] = np.log(sale.abs().where(sale.abs() > 0))
R["niat"] = div(ni, at)
R["nisale"] = div(ni, sale)
R["oiadpat"] = div(oiadp, at)
R["oiadpsale"] = div(oiadp, sale)
R["qalct"] = div(S("actq") - S("invtq").fillna(0), lct)
R["reat"] = div(S("req"), at)
R["relct"] = div(S("req"), lct)
R["saleat"] = div(sale, at)
R["seqat"] = div(S("seqq"), at)
R["wcapat"] = div(wcap, at)
RATIOS = list(R)
out = df[
    ["gvkey", "datadate", "ts", "rdq_imputed", "fyearq", "fqtr", "sic", "tic", "us_hq"]
].copy()
for k, v in R.items():
    out[k] = np.asarray(v, float)
for c in ["atq", "ltq", "ceqq", "cheq", "mibtq", "seqq"]:
    out["raw_" + c] = S(c)
out["raw_ni_ltm"] = ni
out["raw_sale_ltm"] = sale
out["raw_debt"] = debt
out["mcap_cs"] = (S("prccq") * S("cshoq")).where(lambda x: x > 0).fillna(S("mkvaltq"))
out["has_debt"] = (debt > 0).astype(np.int8)
out["q_index"] = out.groupby("gvkey").cumcount()
out = out[out.ts >= "1986-01-01"]
lk = pd.read_csv(
    os.path.join(RAW, "crsp_compustat_link_1970_2025.csv.gz"), dtype={"gvkey": str}
)
lk = lk[
    lk.LPERMNO.notna() & lk.LINKTYPE.isin(["LU", "LC"]) & lk.LINKPRIM.isin(["P", "C"])
]
lk["s"] = pd.to_datetime(lk.LINKDT)
lk["e"] = pd.to_datetime(
    lk.LINKENDDT.replace({"E": "2099-12-31"}), errors="coerce"
).fillna(pd.Timestamp("2099-12-31"))
m = (
    out[["gvkey", "datadate"]]
    .reset_index()
    .merge(lk[["gvkey", "LPERMNO", "s", "e"]], on="gvkey")
)
m = (
    m[(m.datadate >= m.s) & (m.datadate <= m.e)]
    .drop_duplicates("index")
    .set_index("index")
)
out["permno"] = m.LPERMNO.astype("Int64")
nocrsp = out.permno.isna()
out["price_src"] = np.where(nocrsp, "secd", "crsp")
out.loc[nocrsp, "permno"] = (1000000 + out.loc[nocrsp, "gvkey"].astype(int)).astype(
    "Int64"
)
_s = out[nocrsp & out.ts.between("1989-06-01", "2021-01-31")]
_need = {
    f"{g},{(m - k).strftime('%Y-%m')}"
    for g, m in zip(_s.gvkey.values, _s.ts.dt.to_period("M").values)
    for k in range(27)
}
open(os.path.join(DATA, "need_secd_months.txt"), "w").write(
    "\n".join(sorted(_need)) + "\n"
)
lk[["gvkey", "LPERMNO", "s", "e"]].to_csv(
    os.path.join(DATA, "gvkey_permno_map.csv"), index=False
)
out.to_csv(
    os.path.join(OUT, "fund_panel.csv.gz"),
    index=False,
    float_format="%.6g",
    compression={"method": "gzip", "compresslevel": 4},
)
pd.Series(sorted(out.permno.dropna().astype(int).unique())).to_csv(
    os.path.join(DATA, "permnos.txt"), index=False, header=False
)
print(
    f"rows raw {n0}, panel {len(out)}, firms {out.gvkey.nunique()}, CRSP-linked rows {(~nocrsp).mean():.1%}, ratios {len(RATIOS)}"
)
print(out[RATIOS].notna().mean().round(2).sort_values().head(12).to_dict())
