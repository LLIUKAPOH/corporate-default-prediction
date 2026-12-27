"""Assemble a frozen Canadian CCAA test cohort, never fit preprocessing on it."""

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("data/ca")
OUT = Path("data/ca/cohort")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    inv = pd.read_csv(OUT / "issuer_inventory.csv", dtype=str).fillna("")
    events = pd.read_csv(
        OUT / "final_event_registry.csv",
        dtype={"gvkey": str},
        parse_dates=["event_date"],
    )
    blocked = pd.read_csv(OUT / "issuer_exclusions.csv", dtype={"gvkey": str}).fillna(
        ""
    )
    excluded = set(blocked.loc[blocked.exclusion_reason.ne(""), "gvkey"])
    cols = json.loads((OUT / "feature_order.json").read_text())
    hist = pd.read_csv(
        OUT / "fundamental_records_cad.csv.gz",
        dtype={"gvkey": str},
        parse_dates=["datadate", "rdq", "ts", "ipodate", "dldte"],
    )
    hist = hist[~hist.gvkey.isin(excluded)].copy()
    fx = pd.read_csv(OUT / "sources/DEXCAUS.csv", parse_dates=["observation_date"])
    fx["DEXCAUS"] = pd.to_numeric(fx.DEXCAUS, errors="coerce")
    fx = fx.dropna().sort_values("observation_date")
    fx["sales_rate"] = (
        fx.set_index("observation_date")
        .DEXCAUS.rolling("365D", min_periods=100)
        .mean()
        .to_numpy()
    )
    hist = pd.merge_asof(
        hist.sort_values("datadate"),
        fx.rename(columns={"observation_date": "fx_date", "DEXCAUS": "cad_per_usd"}),
        left_on="datadate",
        right_on="fx_date",
        direction="backward",
    )
    assert hist.cad_per_usd.notna().all() and hist.sales_rate.notna().all()
    assert hist.fx_date.le(hist.datadate).all()
    hist["log_at"] = hist.log_at - np.log(hist.cad_per_usd)
    hist["log_sale"] = hist.log_sale - np.log(hist.sales_rate)
    hist = hist.sort_values(["gvkey", "ts", "datadate"]).reset_index(drop=True)
    first = events.sort_values("event_date").drop_duplicates("gvkey").set_index("gvkey")
    hist["event_date"] = hist.gvkey.map(first.event_date)
    hist["event_group_id"] = hist.gvkey.map(first.event_group_id).fillna("")
    hist["uncertain_registry_date"] = pd.to_datetime(
        hist.gvkey.map(blocked.set_index("gvkey").uncertain_registry_date),
        errors="coerce",
    )
    hist["known_prior_insolvency"] = pd.to_datetime(
        hist.gvkey.map(first.prior_insolvency_date), errors="coerce"
    )
    hist = hist[
        (hist.event_date.isna() | hist.ts.lt(hist.event_date))
        & (hist.known_prior_insolvency.isna() | hist.ts.lt(hist.known_prior_insolvency))
    ].reset_index(drop=True)
    last_release = hist.groupby("gvkey").ts.max()
    hist["censor_date"] = hist.gvkey.map(last_release).clip(
        upper=pd.Timestamp("2023-12-31")
    )
    hist["censor_date"] = pd.concat([hist.censor_date, hist.dldte], axis=1).min(axis=1)
    hist["censor_date"] = (
        pd.concat([hist.censor_date, hist.event_date], axis=1)
        .max(axis=1)
        .clip(upper=pd.Timestamp("2023-12-31"))
    )
    hist["censor_date"] = pd.concat(
        [hist.censor_date, hist.uncertain_registry_date - pd.Timedelta(days=1)], axis=1
    ).min(axis=1)
    hist["history_count"] = hist.groupby("gvkey").cumcount() + 1
    from korangi.outcomes import eligible_ccaa

    eligible, keep = eligible_ccaa(hist)
    flow = {
        "feature_history_records": len(hist),
        "eligible_origins_before_outcome_followup": int(eligible.sum()),
        "censored_origins": int((eligible & ~keep).sum()),
        "rows": int(keep.sum()),
    }
    obs = np.flatnonzero(keep)
    meta = (
        hist.iloc[obs][
            [
                "gvkey",
                "datadate",
                "rdq",
                "ts",
                "horizon_end",
                "censor_date",
                "event_date",
                "event_group_id",
                "uncertain_registry_date",
                "history_count",
                "n_features",
                "positive",
            ]
        ]
        .copy()
        .reset_index(drop=True)
    )
    meta = meta.rename(columns={"positive": "y_ccaa_12m"})
    meta["y_ccaa_12m"] = meta.y_ccaa_12m.astype("int8")
    names = inv.set_index("gvkey").conml
    meta["company_name"] = meta.gvkey.map(names)
    meta["primary_2011_2020"] = meta.ts.between("2011-01-01", "2020-12-31").astype(
        "int8"
    )
    meta["row_id"] = meta.gvkey + "|" + meta.ts.dt.strftime("%Y-%m-%d")
    assert not meta.row_id.duplicated().any() and set(meta.y_ccaa_12m) == {0, 1}
    archive = Path("data/07a.zip")
    models = OUT / "frozen_us_models"
    models.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        protocol = json.loads(z.read("protocol.json"))
        scalers = json.loads(z.read("scalers.json"))
        assert protocol["features"]["fund"] == cols and protocol["window"] == 12
        for n in [
            "protocol.json",
            "scalers.json",
            "Logit_fund_12m/model.pkl",
            "Logit_fund_12m/result.json",
            "XGB_fund_12m/model.ubj",
            "XGB_fund_12m/result.json",
        ]:
            target = models / n
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(z.read(n))
    med = np.asarray(scalers["fund"]["median"], dtype="float32")
    iqr = np.asarray(scalers["fund"]["iqr"], dtype="float32")
    assert np.isfinite(med).all() and np.isfinite(iqr).all() and (iqr > 0).all()
    count = hist.groupby("gvkey").cumcount().to_numpy()
    off = np.arange(11, -1, -1)
    wi = np.maximum(obs[:, None] - off, 0)
    valid = count[obs, None] >= off
    raw = hist[cols].to_numpy(dtype="float32")
    raw[~np.isfinite(raw)] = np.nan
    X = np.lib.format.open_memmap(
        OUT / "X_fund_12q.npy", mode="w+", dtype="float32", shape=(len(obs), 12, 56)
    )
    dates = np.full((len(obs), 12), np.datetime64("NaT"), dtype="datetime64[ns]")
    firms = hist.gvkey.to_numpy()
    times = hist.ts.to_numpy()
    for start in range(0, len(obs), 2048):
        end = min(start + 2048, len(obs))
        ii = wi[start:end]
        vv = valid[start:end]
        assert np.all((firms[ii] == meta.gvkey.to_numpy()[start:end, None]) | ~vv)
        assert not ((times[ii] > meta.ts.to_numpy()[start:end, None]) & vv).any()
        a = raw[ii].copy()
        a[~vv] = np.nan
        missing = ~np.isfinite(a)
        z = np.clip((a - med) / iqr, -6, 6)
        z[missing] = 0
        X[start:end] = np.concatenate([z, missing.astype("float32")], axis=-1)
        dates[start:end] = np.where(vv, times[ii], np.datetime64("NaT"))
    assert np.isfinite(X).all()
    X.flush()
    del X
    np.save(OUT / "history_release_dates.npy", dates)
    np.save(OUT / "y_ccaa_12m.npy", meta.y_ccaa_12m.to_numpy(dtype="int8"))
    np.save(OUT / "primary_mask.npy", meta.primary_2011_2020.to_numpy(dtype=bool))
    meta.to_csv(OUT / "test_meta.csv.gz", index=False)
    test = meta.join(hist.iloc[obs][cols].reset_index(drop=True))
    test.to_csv(OUT / "test_tabular_28_raw.csv.gz", index=False)
    hist[
        ["gvkey", "datadate", "rdq", "ts", "cad_per_usd", "sales_rate", "fx_date"]
        + cols
    ].to_csv(OUT / "history_features_usd.csv.gz", index=False)
    neg = meta.y_ccaa_12m.eq(0)
    pos = ~neg
    assert meta.loc[neg, "horizon_end"].le(meta.loc[neg, "censor_date"]).all()
    assert meta.loc[pos, "event_date"].gt(meta.loc[pos, "ts"]).all()
    assert meta.loc[pos, "event_date"].le(meta.loc[pos, "horizon_end"]).all()
    assert meta.loc[pos, "event_date"].le(meta.loc[pos, "censor_date"]).all()
    assert not set(meta.gvkey) & excluded
    byyear = (
        meta.assign(year=meta.ts.dt.year)
        .groupby("year")
        .agg(
            rows=("gvkey", "size"),
            firms=("gvkey", "nunique"),
            positive_rows=("y_ccaa_12m", "sum"),
        )
    )
    byyear.to_csv(OUT / "counts_by_year.csv")
    events_in_test = first.loc[sorted(set(meta.loc[pos, "gvkey"]))].reset_index()
    events_in_test.to_csv(OUT / "events_in_test.csv", index=False)
    primary = meta[meta.primary_2011_2020.eq(1)]
    result = dict(
        flow,
        issuers=int(meta.gvkey.nunique()),
        positive_rows=int(meta.y_ccaa_12m.sum()),
        negative_rows=int((meta.y_ccaa_12m == 0).sum()),
        event_companies=int(meta.loc[pos, "gvkey"].nunique()),
        event_groups=int(meta.loc[pos, "event_group_id"].nunique()),
        primary_2011_2020={
            "rows": len(primary),
            "positive_rows": int(primary.y_ccaa_12m.sum()),
            "event_companies": int(
                primary.loc[primary.y_ccaa_12m.eq(1), "gvkey"].nunique()
            ),
        },
        frozen_US_archive_sha256=sha(archive),
        scaler_fit="US training only; copied unchanged",
        shape=[len(meta), 12, 56],
        label="registered domestic CCAA order within next 12 calendar months",
        negative_definition="No matched registered domestic CCAA in horizon; full observation through horizon required. Not absence of all credit defaults.",
        limitations=[
            "Registry-based endpoint is narrower than US broad default.",
            "Single accounting vintage; no reconstruction of original unrevised financial statements.",
            "Ambiguous registry links cause censoring before the uncertain date; observation-based censoring may be informative.",
            "Current domicile/identifiers cannot certify historic ultimate ownership.",
            "No matching market-cap/price filter because Canadian price channel is outside this experiment.",
            "US saved models use 30.4375-day months; Canada uses calendar months, a small documented target difference.",
        ],
    )
    (OUT / "dataset_manifest.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False)
    )
    hashes = {
        p.name: sha(p)
        for p in [
            OUT / "X_fund_12q.npy",
            OUT / "y_ccaa_12m.npy",
            OUT / "test_meta.csv.gz",
            OUT / "test_tabular_28_raw.csv.gz",
            OUT / "final_event_registry.csv",
            OUT / "issuer_exclusions.csv",
            OUT / "sources/DEXCAUS.csv",
            OUT / "history_release_dates.npy",
        ]
    }
    (OUT / "artifact_hashes.json").write_text(json.dumps(hashes, indent=2))
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
