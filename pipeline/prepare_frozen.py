"""Frozen 07 -> Canada, same primary rows/labels as experiment 10.
Only past quotes select a security; US scalers/weights/macroeconomic meanings stay fixed.
No training, label-based selection, backfilling prices, or forward-looking joins.
"""

import gc
import hashlib
import io
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

P = Path("data/ca/11")
ROOT = P.parents[1]
OLD = P.parent / "cohort"
OUT = P / "canada_07_inputs"
ARCHIVE = Path("data/07.zip")
SPEC = json.loads((ROOT / "us/processed/features.json").read_text())
FF = SPEC["fundamental"]
MF = SPEC["market_firm"]
MM = SPEC["market_macro"]
FM = MF + MM


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def dump(p, obj):
    Path(p).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def partition():
    assert (P / "extraction_complete.json").exists()
    dest = P / "buckets"
    dest.mkdir(exist_ok=True)
    if (dest / "complete.json").exists():
        return
    writers = {}
    counts = {}
    try:
        for f in sorted((P / "daily_parts").glob("*.parquet")):
            d = pd.read_parquet(f)
            d = d[d.tpci.eq("0") & d.curcdd.isin(["CAD", "USD"])].copy()
            d["datadate"] = pd.to_datetime(d.datadate)
            for b, g in d.groupby(d.gvkey % 32):
                t = pa.Table.from_pandas(g, preserve_index=False)
                if b not in writers:
                    writers[b] = pq.ParquetWriter(
                        dest / f"b{b:02d}.parquet", t.schema, compression="zstd"
                    )
                writers[b].write_table(t)
                counts[int(b)] = counts.get(int(b), 0) + len(g)
    finally:
        for w in writers.values():
            w.close()
    dump(dest / "complete.json", counts)


def daily_features(d, fx, macro):
    """One issuer/security/currency series. Output sorted and strictly dated."""
    d = d.sort_values("datadate").reset_index(drop=True)
    cols = ["datadate", "prccd", "prchd", "prcld", "cshoc", "cshtrd", "ajexdi", "trfd"]
    d = d.drop_duplicates(cols)
    conflict = d.duplicated("datadate", keep=False)
    nconf = int(conflict.sum())
    d = d[~conflict].copy()
    d = pd.merge_asof(
        d.sort_values("datadate"),
        fx,
        left_on="datadate",
        right_on="fx_date",
        direction="backward",
        tolerance=pd.Timedelta(days=10),
    )
    rate = np.where(d.curcdd.eq("CAD"), d.cad_per_usd, 1.0)
    close = d.prccd / rate
    valid = close.gt(0) & np.isfinite(close) & d.ajexdi.gt(0) & np.isfinite(d.ajexdi)
    factor = d.trfd.where(d.trfd.gt(0) & np.isfinite(d.trfd), 1.0)
    total = close * factor / d.ajexdi
    valid &= total.gt(0) & np.isfinite(total)
    d = d.loc[valid].copy()
    close = close.loc[valid]
    total = total.loc[valid]
    if d.empty:
        return None
    d = d.reset_index(drop=True)
    close = close.reset_index(drop=True)
    total = total.reset_index(drop=True)
    hi = d.prchd / np.where(d.curcdd.eq("CAD"), d.cad_per_usd, 1.0)
    lo = d.prcld / np.where(d.curcdd.eq("CAD"), d.cad_per_usd, 1.0)
    fallback = ~(hi.gt(0) & np.isfinite(hi) & lo.gt(0) & np.isfinite(lo))
    hi = np.maximum(hi.where(hi.gt(0) & np.isfinite(hi), close), close)
    lo = np.minimum(lo.where(lo.gt(0) & np.isfinite(lo), close), close)
    ret = total.pct_change(fill_method=None)
    lr = np.log1p(ret.fillna(0).clip(-0.99, 10))
    logidx = lr.cumsum() - lr.iloc[0]
    mac = macro.reindex(pd.DatetimeIndex(d.datadate))
    rm = pd.Series(mac._vwretd.to_numpy())
    sp = pd.Series(mac._sprtrn.to_numpy())

    def roll(s, w, f, mp=None):
        return getattr(s.rolling(w, min_periods=mp or int(w * 0.8)), f)()

    f = pd.DataFrame(index=d.index)
    cap = close * d.cshoc / 1000000.0
    f["mcap"] = cap.where(cap.gt(0))
    f["log_mcap"] = np.log(f.mcap)
    f["log_price"] = np.log(np.minimum(close, 15.0))
    f["rsize"] = np.log(cap * 1000 / pd.Series(mac._vwtotval.to_numpy()))
    for w, n in [(21, "1m"), (63, "3m"), (126, "6m"), (252, "12m")]:
        f["ret_" + n] = roll(lr, w, "sum")
    for w, n in [(21, "1m"), (63, "3m"), (252, "12m")]:
        f["vol_" + n] = roll(ret, w, "std") * np.sqrt(252)
    lm = np.log1p(sp.fillna(0))
    for w, n in [(63, "3m"), (252, "12m")]:
        f["exret_" + n] = f["ret_" + n] - roll(lm, w, "sum")
    cov = roll(ret * rm, 252, "mean") - roll(ret, 252, "mean") * roll(rm, 252, "mean")
    f["beta_12m"] = cov / (roll(rm * rm, 252, "mean") - roll(rm, 252, "mean") ** 2)
    dd = np.exp(logidx - roll(logidx, 252, "max", 1)) - 1
    f["maxdd_12m"] = roll(dd, 252, "min", 1)
    dv = (close * d.cshtrd).where(lambda x: x > 0)
    f["amihud_3m"] = roll(ret.abs() / dv * 1000000.0, 63, "mean", 20)
    f["turnover_3m"] = roll(d.cshtrd / d.cshoc.where(d.cshoc > 0), 63, "mean", 20)
    f["zero_ret_3m"] = roll((ret == 0).astype(float), 63, "mean", 20)
    f["hl_spread_3m"] = roll((hi - lo) / close, 63, "mean", 20)
    logprice = np.column_stack(
        [logidx, logidx + np.log(hi / close), logidx + np.log(lo / close)]
    )
    return dict(
        dates=d.datadate.to_numpy(dtype="datetime64[D]"),
        features=f,
        logprice=logprice,
        liquidity=dv.rolling(63, min_periods=1).sum().fillna(0).to_numpy(),
        hl_fallback=fallback.loc[valid].to_numpy()
        if len(fallback) != len(d)
        else fallback.to_numpy(),
        trfd_fallback=~d.trfd.gt(0).to_numpy(),
        conflicts=nconf,
        currency=str(d.curcdd.iloc[0]),
        iid=str(d.iid.iloc[0]),
        fx_dates=d.fx_date.to_numpy(dtype="datetime64[D]"),
    )


def choose_series(series, asof):
    candidates = []
    for s in series:
        end = int(np.searchsorted(s["dates"], asof, side="right") - 1)
        if end < 0:
            continue
        age = int((asof - s["dates"][end]).astype(int))
        if age > 31:
            continue
        score = (age <= 7, s["currency"] == "CAD", float(s["liquidity"][end]), -age)
        candidates.append((score, s["iid"], s, end))
    if not candidates:
        return (None, None)
    candidates.sort(key=lambda v: (v[0], v[1]), reverse=True)
    return (candidates[0][2], candidates[0][3])


def price_window(s, end, scaler, D=504):
    out = np.zeros((D, 4), np.float16)
    out[:, 3] = 1
    if s is None:
        return (out, 0)
    v = s["logprice"][max(0, end - D + 1) : end + 1] - s["logprice"][end, 0]
    miss = ~np.isfinite(v).all(1)
    z = np.clip((v - np.asarray(scaler["med"])) / np.asarray(scaler["iqr"]), -6, 6)
    z[miss] = 0
    out[-len(v) :, :3] = z
    out[-len(v) :, 3] = miss
    return (out, int((~miss).sum()))


def scale_hist(a, wi, valid, sc):
    med = np.asarray(sc["median"], np.float32)
    iqr = np.asarray(sc["iqr"], np.float32)
    v = a[wi].copy()
    v[~valid] = np.nan
    miss = ~np.isfinite(v)
    z = np.clip((v - med) / iqr, -6, 6)
    z[miss] = 0
    return np.concatenate([z, miss.astype(np.float32)], axis=-1)


def accounting(hist):
    import importlib.util

    sp = importlib.util.spec_from_file_location(
        "ca_features", Path("pipeline/features.py")
    )
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    cols = mod.IDS + mod.STOCK + mod.FLOW
    d = pd.read_csv(
        P.parent / "raw/compustat_canada_quarterly_all_fields_1987_2026.csv.gz",
        usecols=cols,
        dtype={"gvkey": int},
        low_memory=False,
    )
    sic = pd.to_numeric(d.sic, errors="coerce")
    d = d[
        d["loc"].eq("CAN")
        & d.curcdq.eq("CAD")
        & d.indfmt.eq("INDL")
        & d.datafmt.eq("STD")
        & d.consol.eq("C")
        & sic.notna()
        & ~sic.between(6000, 6999)
    ].copy()
    for c in mod.STOCK + mod.FLOW:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["datadate"] = pd.to_datetime(d.datadate)
    d["rdq"] = pd.to_datetime(d.rdq, errors="coerce")
    d["_nn"] = d[mod.STOCK + mod.FLOW].notna().sum(axis=1) + 100 * d.rdq.notna()
    d = d.sort_values(["gvkey", "datadate", "_nn"]).drop_duplicates(
        ["gvkey", "datadate"], keep="last"
    )
    cols = ["gvkey", "datadate", "atq", "ltq", "mibtq", "cheq", "ceqq", "dlcq", "dlttq"]
    r = hist[["gvkey", "datadate", "niat", "cad_per_usd", "sales_rate"]].merge(
        d[cols], on=["gvkey", "datadate"], how="left", validate="one_to_one", sort=False
    )
    c = pd.read_csv(
        OLD / "fundamental_records_cad.csv.gz",
        usecols=["gvkey", "datadate", "raw_sale_ltm_cad_millions"],
        parse_dates=["datadate"],
    )
    r = r.merge(
        c, on=["gvkey", "datadate"], how="left", sort=False, validate="one_to_one"
    )
    for col in ["atq", "ltq", "mibtq", "cheq", "ceqq", "dlcq", "dlttq"]:
        r[col] = r[col] / r.cad_per_usd
    r["ni_ltm"] = hist.niat.to_numpy() * r.atq * r.cad_per_usd / r.sales_rate
    r["sale_ltm"] = r.raw_sale_ltm_cad_millions / r.sales_rate
    r["debt"] = (r.dlcq.fillna(0) + r.dlttq.fillna(0)).where(
        r.dlcq.notna() | r.dlttq.notna()
    )
    return r


def main():
    partition()
    OUT.mkdir(exist_ok=True)
    meta = pd.read_csv(
        OLD / "test_meta.csv.gz", parse_dates=["datadate", "ts", "event_date"]
    )
    meta = meta[meta.primary_2011_2020.eq(1)].reset_index(drop=True)
    assert len(meta) == 39929 and int(meta.y_ccaa_12m.sum()) == 175
    old10 = ROOT / "10/foundation_full_inputs/ca_test.csv.gz"
    check = pd.read_csv(old10, dtype={"row_id": str})
    assert meta.row_id.tolist() == check.row_id.tolist()
    assert np.array_equal(meta.y_ccaa_12m, check.y)
    hist = pd.read_csv(
        OLD / "history_features_usd.csv.gz", parse_dates=["datadate", "ts"]
    )
    last = meta.groupby("gvkey").ts.max()
    hist = (
        hist[hist.gvkey.isin(last.index) & hist.ts.le(hist.gvkey.map(last))]
        .sort_values(["gvkey", "ts", "datadate"])
        .reset_index(drop=True)
    )
    assert not hist.duplicated(["gvkey", "datadate", "ts"]).any()
    hist["_index"] = np.arange(len(hist))
    ix = (
        pd.Series(
            hist.index,
            index=pd.MultiIndex.from_frame(hist[["gvkey", "datadate", "ts"]]),
        )
        .reindex(pd.MultiIndex.from_frame(meta[["gvkey", "datadate", "ts"]]))
        .to_numpy()
    )
    assert np.isfinite(ix).all()
    ix = ix.astype(int)
    counts = hist.groupby("gvkey").cumcount().to_numpy()
    off = np.arange(11, -1, -1)
    wi = np.maximum(ix[:, None] - off, 0)
    valid = counts[ix, None] >= off
    assert (
        (hist.gvkey.to_numpy()[wi] == meta.gvkey.to_numpy()[:, None]) | ~valid
    ).all()
    assert ((hist.ts.to_numpy()[wi] <= meta.ts.to_numpy()[:, None]) | ~valid).all()
    fx = pd.read_csv(
        OLD / "sources/DEXCAUS.csv", parse_dates=["observation_date"]
    ).rename(columns={"observation_date": "fx_date", "DEXCAUS": "cad_per_usd"})
    fx["cad_per_usd"] = pd.to_numeric(fx.cad_per_usd, errors="coerce")
    fx = fx.dropna().sort_values("fx_date")
    macro = (
        pd.read_csv(ROOT / "us/data/macro_daily.csv", parse_dates=["date"])
        .set_index("date")
        .sort_index()
    )
    acct = accounting(hist)
    with zipfile.ZipFile(ARCHIVE) as z:
        assert json.loads(z.read("status.json"))["status"] == "complete"
        scales = json.loads(z.read("scalers.json"))
        sel = json.loads(z.read("selected.json"))
        for c in ["fund", "mkt", "price"]:
            (OUT / f"{c}.pt").write_bytes(
                z.read(f"trials/{c}/depth{sel[c]['layers']}.pt")
            )
        for c in ["price_mkt", "price_mkt_fund"]:
            (OUT / f"{c}.pt").write_bytes(z.read(f"fusion_{c}.pt"))
        for name in ["scalers.json", "selected.json"]:
            (OUT / name).write_bytes(z.read(name))
    shutil.copy2(ROOT / "10/foundation_full_inputs/legacy_K.py", OUT / "legacy_K.py")
    price = np.lib.format.open_memmap(
        OUT / "price.npy", mode="w+", dtype="float16", shape=(len(meta), 504, 4)
    )
    price[:] = 0
    price[:, :, 3] = 1
    market = np.full((len(hist), len(FM)), np.nan, np.float32)
    audit = pd.DataFrame(index=hist.index)
    audit["selected_iid"] = ""
    audit["currency"] = ""
    audit["last_trade_date"] = pd.NaT
    audit["observed_price_days"] = 0
    audit["price_span_days"] = 0
    audit["max_quote_gap_days"] = 0
    audit["hl_fallback_days"] = 0
    audit["dividend_factor_fallback_days"] = 0
    audit["price_full_504"] = False
    audit["market_252_history"] = False
    audit["security_candidates"] = 0
    obsmap = {int(v): i for i, v in enumerate(ix)}
    issues = []
    for bucket in range(32):
        path = P / "buckets" / f"b{bucket:02d}.parquet"
        if not path.exists():
            continue
        daily = pd.read_parquet(path)
        for gv, records in daily.groupby("gvkey", sort=False):
            h = hist[hist.gvkey.eq(gv)]
            if h.empty:
                continue
            series = []
            for (iid, cur), d in records.groupby(["iid", "curcdd"], sort=True):
                s = daily_features(d, fx, macro)
                if s is not None:
                    series.append(s)
                    if s["conflicts"]:
                        issues.append(
                            dict(
                                gvkey=int(gv),
                                iid=iid,
                                currency=cur,
                                conflicting_rows_excluded=s["conflicts"],
                            )
                        )
            for row in h.itertuples():
                n = row.Index
                asof = np.datetime64(row.ts - pd.Timedelta(days=1), "D")
                s, end = choose_series(series, asof)
                audit.loc[n, "security_candidates"] = len(series)
                if s is None:
                    continue
                assert s["dates"][end] <= asof
                a = s["features"].iloc[end].copy()
                ac = acct.iloc[n]
                mc = a.mcap
                mta = mc + ac.ltq + (ac.mibtq if np.isfinite(ac.mibtq) else 0)
                if not np.isfinite(mta) or mta <= 0:
                    mta = np.nan
                be = ac.ceqq + 0.1 * (mc - ac.ceqq)
                a["mb"] = mc / max(be, 1.0) if np.isfinite(be) else np.nan
                a["tlmta"] = ac.ltq / mta
                a["nimta"] = ac.ni_ltm / mta
                a["cashmta"] = ac.cheq / mta
                a["mve_tl"] = mc / ac.ltq if ac.ltq > 0 else np.nan
                a["ep"] = ac.ni_ltm / mc
                a["sale_mcap"] = ac.sale_ltm / mc
                a["debt_mcap"] = ac.debt / mc
                market[n, : len(MF)] = a.reindex(MF).to_numpy(np.float32)
                start = max(0, end - 503)
                dates = s["dates"][start : end + 1]
                age = int((asof - dates[-1]).astype(int))
                gap = int(np.diff(dates).astype(int).max()) if len(dates) > 1 else 0
                span = int((dates[-1] - dates[0]).astype(int))
                audit.loc[
                    n,
                    [
                        "selected_iid",
                        "currency",
                        "last_trade_date",
                        "observed_price_days",
                        "price_span_days",
                        "max_quote_gap_days",
                        "hl_fallback_days",
                        "dividend_factor_fallback_days",
                        "price_full_504",
                        "market_252_history",
                    ],
                ] = [
                    s["iid"],
                    s["currency"],
                    pd.Timestamp(dates[-1]),
                    len(dates),
                    span,
                    gap,
                    int(s["hl_fallback"][start : end + 1].sum()),
                    int(s["trfd_fallback"][start : end + 1].sum()),
                    len(dates) == 504 and age <= 7 and (gap <= 10) and (span <= 800),
                    end >= 251
                    and age <= 7
                    and (
                        int((s["dates"][end] - s["dates"][end - 251]).astype(int))
                        <= 400
                    )
                    and np.isfinite(mc),
                ]
                if n in obsmap:
                    z, nvalid = price_window(s, end, scales["price"])
                    price[obsmap[n]] = z
                    assert nvalid == len(dates)
        del daily
        gc.collect()
        print(
            "BUCKET",
            bucket,
            "observed histories",
            int(audit.last_trade_date.notna().sum()),
            flush=True,
        )
    price.flush()
    del price
    origin = hist[["ts"]].assign(
        _idx=np.arange(len(hist)), asof=hist.ts - pd.Timedelta(days=1)
    )
    mac = pd.merge_asof(
        origin.sort_values("asof"),
        macro[MM].reset_index(),
        left_on="asof",
        right_on="date",
        direction="backward",
    ).sort_values("_idx")
    assert (mac.date.le(mac["asof"]) | mac.date.isna()).all()
    market[:, len(MF) :] = mac[MM].to_numpy(np.float32)
    market[~np.isfinite(market)] = np.nan
    for channel, a in [("fund", hist[FF].to_numpy(np.float32)), ("mkt", market)]:
        out = np.lib.format.open_memmap(
            OUT / f"{channel}.npy",
            mode="w+",
            dtype="float32",
            shape=(len(meta), 12, a.shape[1] * 2),
        )
        for start in range(0, len(meta), 512):
            out[start : start + 512] = scale_hist(
                a, wi[start : start + 512], valid[start : start + 512], scales[channel]
            )
        assert np.isfinite(out).all()
        out.flush()
        del out
    cover = meta.copy().join(audit.iloc[ix].reset_index(drop=True))
    cover["available_financial_quarters"] = valid.sum(1)
    cover["market_observed_quarters"] = (
        audit.last_trade_date.notna().to_numpy()[wi] & valid
    ).sum(1)
    cover["market_252_quarters"] = (
        audit.market_252_history.to_numpy()[wi] & valid
    ).sum(1)
    cover["market_full_12q"] = cover.market_252_quarters.eq(12)
    cover["strict_common"] = (
        cover.price_full_504
        & cover.market_full_12q
        & cover.available_financial_quarters.eq(12)
    )
    cover["mcap_usd_millions"] = market[ix, MF.index("mcap")]
    cover["under_original_10bn_cap"] = cover.mcap_usd_millions.lt(10000)
    cover.to_csv(OUT / "coverage.csv.gz", index=False)
    meta.to_csv(OUT / "meta.csv.gz", index=False)
    with zipfile.ZipFile("data/10.zip") as z:
        ref = pd.read_csv(
            io.BytesIO(z.read("ca_test_predictions.csv.gz")), compression="gzip"
        )
    assert meta.row_id.tolist() == ref.row_id.tolist() and np.array_equal(
        meta.y_ccaa_12m, ref.y
    )
    ref.to_csv(OUT / "reference_10_predictions.csv.gz", index=False)
    hist[["gvkey", "datadate", "ts"]].join(audit).to_csv(
        P / "history_coverage.csv.gz", index=False
    )
    pd.DataFrame(issues).to_csv(P / "conflicting_daily_records.csv", index=False)
    pd.DataFrame(market, columns=FM).isna().mean().rename("missing_fraction").to_csv(
        P / "market_feature_missingness.csv"
    )
    subsets = {
        "all_previous_test_rows": np.ones(len(meta), bool),
        "any_recent_price": cover.observed_price_days.gt(0),
        "complete_price_504": cover.price_full_504,
        "complete_market_12q": cover.market_full_12q,
        "strict_common": cover.strict_common,
    }
    report = {}
    for name, mask in subsets.items():
        x = meta[mask]
        report[name] = dict(
            rows=len(x),
            firms=x.gvkey.nunique(),
            positive_rows=int(x.y_ccaa_12m.sum()),
            event_companies=x.loc[x.y_ccaa_12m.eq(1), "gvkey"].nunique(),
            event_groups=x.loc[x.y_ccaa_12m.eq(1), "event_group_id"].nunique(),
        )
    report["currency_rows"] = cover.currency.value_counts().to_dict()
    report["rows_with_high_low_fallback"] = int(cover.hl_fallback_days.gt(0).sum())
    report["rows_with_dividend_factor_fallback"] = int(
        cover.dividend_factor_fallback_days.gt(0).sum()
    )
    dump(OUT / "coverage_summary.json", report)
    protocol = dict(
        experiment="11_frozen_07_Canada_12m",
        primary="all 39929 rows from experiment 10, unchanged order and labels",
        target="Registered domestic CCAA in next 12 calendar months",
        output_index=3,
        models=["fund", "mkt", "price", "price_mkt", "price_mkt_fund"],
        features={"fund": FF, "mkt": FM},
        scalers="Exact saved US 07 training scalers; no fit on Canada",
        securities="tpci=0 CAD/USD; per origin prefer age<=7d, then CAD, then trailing63d USD turnover; tie iid descending; never current prican or future volume",
        prices="Latest 504 observations strictly before origin, <=31d freshness; USD adjusted total-return log index; missing history padded with original missing flag; high/low fallback to close; missing trfd->1 as in legacy US Security Daily",
        currency="CAD daily quotes / historical CAD-per-USD spot; balance sheet quarter-end FX and LTM flows trailing-year FX as previous CA test",
        market_benchmark="Frozen original US/global macro factors and US S&P/CRSP benchmark, NOT a newly defined Canadian TSX benchmark",
        strict_sensitivity="Price:504 valid observations, last quote<=7d, gaps<=10d, span<=800d. Market:12 available quarters, each with252 observations within400d, last quote<=7d and observed market cap.",
        limitations=[
            "Endpoint differs from broad US default; not a pure country-only effect.",
            "Single accounting and Security Daily vintage; historical revisions/identities not reconstructed.",
            "Accounting releases known by origin; no imputation of release dates.",
            "Macro series preserve legacy pipeline availability/vintage limitations.",
            "Common-stock issuer links via gvkey; no historical primary-security flag available.",
            "Rows without market/price inputs retained. scores rely on missing flags. Report observed/complete subsets separately.",
            "No new 10bn cap screen; same previous CA cohort, cap flag supplied.",
            "Do not interpret all-missing price scores as price evidence.",
            "Stable log differences avoid overflow; prices converted to USD before return calculation.",
        ],
        source_archive_sha256=sha(ARCHIVE),
        coverage=report,
    )
    protocol["files"] = {
        f.name: sha(f)
        for f in OUT.iterdir()
        if f.is_file() and f.name != "manifest.json"
    }
    dump(OUT / "manifest.json", protocol)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
