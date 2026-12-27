"""Availability-safe CAD quarterly accounting ratios; formulas match US fundamental channel.
Missing releases remain unknown; no training/scaler fitting on Canada.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("data/ca")
OUT = Path("data/ca/cohort")
STOCK = "actq apq atq ceqq cheq chq dlcq dlttq invtq lctq ltq mibtq ppentq pstkq rectq req seqq wcapq cshoq prccq mkvaltq".split()
FLOW = "saleq revtq cogsq niq ibq oiadpq oibdpq piq xintq xsgaq dpq txtq".split()
IDS = "gvkey datadate rdq fyearq fqtr sic loc curcdq indfmt datafmt consol ipodate dldte dlrsn".split()


def divide(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return np.divide(a, b, out=np.full_like(a, np.nan), where=np.isfinite(b) & (b > 0))


def main():
    df = pd.read_csv(
        ROOT / "raw/compustat_canada_quarterly_all_fields_1987_2026.csv.gz",
        usecols=IDS + STOCK + FLOW,
        dtype={"gvkey": str},
        low_memory=False,
    )
    for c in ["datadate", "rdq", "ipodate", "dldte"]:
        df[c] = pd.to_datetime(df[c], errors="coerce")
    sic = pd.to_numeric(df.sic, errors="coerce")
    df = df[
        df["loc"].eq("CAN")
        & df.curcdq.eq("CAD")
        & df.indfmt.eq("INDL")
        & df.datafmt.eq("STD")
        & df.consol.eq("C")
        & sic.notna()
        & ~sic.between(6000, 6999)
    ].copy()
    for c in STOCK + FLOW:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["_nn"] = df[STOCK + FLOW].notna().sum(axis=1) + 100 * df.rdq.notna()
    df = (
        df.sort_values(["gvkey", "datadate", "_nn"])
        .drop_duplicates(["gvkey", "datadate"], keep="last")
        .sort_values(["gvkey", "datadate"])
        .reset_index(drop=True)
    )
    df["release"] = df.rdq.where(df.rdq.ge(df.datadate))
    g = df.groupby("gvkey", sort=False)
    gaps = (df.datadate - g.datadate.shift(1)).dt.days
    cont4 = pd.Series(True, index=df.index)
    for k in range(3):
        cont4 &= gaps.groupby(df.gvkey).shift(k).between(60, 120)
    cont4 &= (df.datadate - g.datadate.shift(3)).dt.days.between(250, 290)
    releases = pd.concat([g.release.shift(k) for k in range(5)], axis=1)
    all4 = releases.iloc[:, :4].notna().all(axis=1)
    ts = releases.max(axis=1).where(df.release.notna())
    for c in FLOW:
        df[c[:-1] + "_ltm"] = (
            g[c]
            .rolling(4, min_periods=4)
            .sum()
            .reset_index(level=0, drop=True)
            .where(cont4 & all4)
        )

    def L(c):
        return df[c + "_ltm"]

    def S(c):
        return df[c]

    df["chq"] = df.chq.fillna(df.cheq)
    ni, sale, oiadp, dp = (L("ni"), L("sale"), L("oiadp"), L("dp"))
    ebit = (L("pi") + L("xint").fillna(0)).where(L("pi").notna())
    at, lct, lt = (S("atq"), S("lctq"), S("ltq"))
    previnv = g.invtq.shift(4).where(
        (df.datadate - g.datadate.shift(4)).dt.days.between(340, 390)
        & releases.iloc[:, 4].notna()
    )
    wcap = S("wcapq").fillna(S("actq") - lct)
    R = {}
    R["actlct"] = divide(S("actq"), lct)
    R["apsale"] = divide(S("apq"), sale)
    R["cashat"] = divide(S("cheq"), at)
    R["chat"] = divide(S("chq"), at)
    R["chlct"] = divide(S("chq"), lct)
    R["ebitdp_at"] = divide(ebit + dp, at)
    R["ebitat"] = divide(ebit, at)
    R["ebitsale"] = divide(ebit, sale)
    R["fat"] = np.where(
        S("dlcq").notna() | S("dlttq").notna(),
        divide(S("dlcq").fillna(0) + 0.5 * S("dlttq").fillna(0), at),
        np.nan,
    )
    R["invchinvt"] = divide(S("invtq") - previnv, S("invtq"))
    R["invtsale"] = divide(S("invtq"), sale)
    R["lctch_at"] = divide(lct - S("chq"), at)
    R["lctat"] = divide(lct, at)
    R["lctlt"] = divide(lct, lt)
    R["lctsale"] = divide(lct, sale)
    R["ltat"] = divide(lt, at)
    R["log_at"] = np.log(at.where(at > 0))
    R["log_sale"] = np.log(sale.abs().where(sale.abs() > 0))
    R["niat"] = divide(ni, at)
    R["nisale"] = divide(ni, sale)
    R["oiadpat"] = divide(oiadp, at)
    R["oiadpsale"] = divide(oiadp, sale)
    R["qalct"] = divide(S("actq") - S("invtq").fillna(0), lct)
    R["reat"] = divide(S("req"), at)
    R["relct"] = divide(S("req"), lct)
    R["saleat"] = divide(sale, at)
    R["seqat"] = divide(S("seqq"), at)
    R["wcapat"] = divide(wcap, at)
    out = df[["gvkey", "datadate", "rdq", "ipodate", "dldte", "dlrsn", "sic"]].copy()
    out["ts"] = ts
    out["raw_at_cad_millions"] = at
    out["raw_sale_ltm_cad_millions"] = sale
    out["valid_ltm"] = cont4 & all4
    for k, v in R.items():
        out[k] = np.asarray(v, float)
    out = out.replace([np.inf, -np.inf], np.nan)
    out["n_features"] = out[list(R)].notna().sum(axis=1)
    out = out[
        out.ts.notna()
        & out.ts.ge(out.datadate)
        & out.ts.le(out.datadate + pd.Timedelta(days=365))
        & out.raw_at_cad_millions.gt(0)
    ]
    out = out[
        (out.ipodate.isna() | out.ts.ge(out.ipodate))
        & (out.dldte.isna() | out.ts.lt(out.dldte))
    ]
    out = (
        out.sort_values(["gvkey", "ts", "datadate"])
        .drop_duplicates(["gvkey", "ts"], keep="last")
        .reset_index(drop=True)
    )
    out["history_count"] = out.groupby("gvkey").cumcount() + 1
    out.to_csv(OUT / "fundamental_records_cad.csv.gz", index=False)
    (OUT / "feature_order.json").write_text(json.dumps(list(R), indent=2))
    print(
        "Feature records",
        len(out),
        "issuers",
        out.gvkey.nunique(),
        "origins2010-2022",
        out.ts.between("2010-01-01", "2022-12-31").sum(),
        flush=True,
    )


if __name__ == "__main__":
    main()
