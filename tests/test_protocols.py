"""Small artificial inputs only. No network, optimization or stored observations."""

import csv
import gzip
import importlib
import os
import pkgutil
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd
import pytest
import torch

import korangi
from korangi import context, full, grouped, models, temporal, top5


def test_modules_import():
    for module in pkgutil.iter_modules(korangi.__path__):
        importlib.import_module("korangi." + module.name)


def test_us_events(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    work = tmp_path / "data"
    work.mkdir()
    (work / "compustat_firms.csv").write_text("gvkey,dlrsn,dldte\nA,02,2001-03-01\n")
    (work / "edgar_8k_events.csv").write_text(
        "gvkey,items,filing_date\nA,2.04,2001-01-01\nB,2.04,2002-03-01\nA,1.03,2009-01-01\n"
    )
    (work / "cds_events_matched.csv").write_text("cls,gvkey,event_date\n")
    for name in [
        "crsp_compustat_link_1970_2025",
        "crsp_delistings_1986_2025",
        "sp_ratings_1987_2017",
    ]:
        with gzip.open(raw / (name + ".csv.gz"), "wt") as f:
            f.write("gvkey\n")
    subprocess.run(
        [sys.executable, "-m", "pipeline.s1_defaults"],
        env={**os.environ, "KR_RAW": str(raw), "KR_ROOT": str(tmp_path)},
        check=True,
    )
    with (tmp_path / "processed/defaults.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["default_date"] for r in rows] == ["2001-01-01", "2009-01-01"]
    assert rows[0]["sources"] == "8k204|dlrsn02"


def test_splits():
    m = pd.DataFrame(
        dict(
            ts=pd.to_datetime(
                [
                    "2000-01-01",
                    "2004-01-01",
                    "2006-01-01",
                    "2009-01-01",
                    "2012-01-01",
                    "2021-01-01",
                ]
            )
        )
    )
    assert {k: v.tolist() for k, v in temporal.splits(m).items()} == dict(
        train=[0], val=[2], test=[4]
    )
    m = pd.DataFrame(
        dict(gvkey=np.repeat(list("abcdefgh"), 2), y_36m=np.repeat([1, 0] * 4, 2))
    )
    a = models.firm_folds(m, k=2)
    assert (a[::2] == a[1::2]).all()
    np.testing.assert_array_equal(a, models.firm_folds(m, k=2))


def test_train_only_and_padding():
    raw = {"fund": np.array([[1], [3], [999]], dtype=np.float32)}
    ix = np.zeros((2, 12), dtype=int)
    ix[0, -1] = 1
    ix[1, -1] = 2
    valid = np.zeros_like(ix, dtype=bool)
    valid[:, -2:] = True
    arrays, scalers = grouped.scale_fold(raw, ix, valid, np.array([0]), models)
    assert scalers["fund"]["median"] == [2]
    np.testing.assert_array_equal(arrays["fund"][1, 0], [0, 1])
    np.testing.assert_array_equal(arrays["fund"][1, -1], [6, 0])


def test_transfer():
    assert (
        context.DEFAULTS["context_rows"] == 8192
        and full.DEFAULTS["context_rows"] == 49944
    )
    for module in (context, full):
        fit = module.preprocess_fit(np.array([[1, 2], [3, 2]]))
        x = module.preprocess_apply(np.array([[np.nan, 999]]), *fit)
        np.testing.assert_array_equal(x, [[0, 6, 1, 0]])


def test_fusion_and_selection():
    models.set_seed(42)
    sizes = {"fund": (12, 56), "mkt": (12, 96), "price": (63, 4)}
    branches = {
        k: models.TEPModel(t, f, layers=1, M=12, heads=2) for k, (t, f) in sizes.items()
    }
    with torch.inference_mode():
        y = models.Multimodal(branches).eval()(
            {k: torch.zeros(2, *v) for k, v in sizes.items()}
        )
    assert y.shape == (2, 6) and torch.isfinite(y).all()
    trials = [dict(layers=d, val_auc=0.7) for d in temporal.DEPTHS]
    assert temporal.choose(trials)["layers"] == 1
    with pytest.raises(ValueError):
        temporal.choose(trials[:-1])


def test_shapley():
    values = {
        frozenset(k): v for k, v in [("", 0), ("a", 0.2), ("b", 0.4), ("ab", 0.8)]
    }
    assert models.shapley(values, "ab") == pytest.approx(dict(a=0.3, b=0.5))


def test_top5(tmp_path):
    archive = tmp_path / "scores.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr(
            "a",
            gzip.compress(b"gvkey,datadate,ts,p_12m,y_12m\nB,d,t,.9,0\nA,d,t,.9,1\n"),
        )
    with zipfile.ZipFile(archive) as z:
        rows = top5.load_predictions(z, "a")
    assert top5.positive_cases_in_top(rows, 1) == {("A", "d", "t")}


def test_ccaa_boundaries():
    from korangi.outcomes import eligible_ccaa

    m = pd.DataFrame(
        dict(
            ts=pd.to_datetime(["2016-02-29"] * 5),
            event_date=pd.to_datetime(
                ["2016-02-29", "2017-02-28", None, None, "2016-09-01"]
            ),
            censor_date=pd.to_datetime(
                ["2017-02-28"] * 3 + ["2017-02-27", "2016-08-01"]
            ),
            history_count=4,
            n_features=14,
        )
    )
    _, keep = eligible_ccaa(m)
    assert m.positive.tolist() == [False, True, False, False, True]
    assert keep.tolist() == [True, True, True, False, False]


def test_prices_exclude_origin_and_stale_quotes(tmp_path):
    p = pd.DataFrame(
        {"permno": [1] * 3, "date": ["2019-12-30", "2019-12-31", "2020-01-01"]}
    )
    for c in ("close_idx", "high_idx", "low_idx"):
        p[c] = [1, 2, 1000]
    p.to_csv(tmp_path / "prices_00.csv", index=False)
    meta = pd.DataFrame(
        dict(permno=[1, 1], ts=pd.to_datetime(["2020-01-01", "2020-04-01"]))
    )
    scal = {}
    x = models._price_windows(tmp_path, meta, 3, np.array([0]), models.DEFAULTS, scal)
    assert x[0, :, 3].tolist() == [1, 0, 0] and x[1, :, 3].tolist() == [1, 1, 1]
    assert scal["price"]["med"][0] == pytest.approx(np.log(0.5) / 2)


def test_historical_tensor_round_trip(tmp_path, monkeypatch):
    import json

    monkeypatch.delenv("KR_SMOKE", raising=False)
    source = tmp_path / "us"
    source.mkdir()
    (source / "features.json").write_text(
        json.dumps(
            {
                "fundamental": ["ratio"],
                "market_firm": ["volatility"],
                "market_macro": ["rate"],
            }
        )
    )
    panel = pd.DataFrame(
        dict(
            gvkey=["001", "002", "003"],
            permno=[1, 2, 3],
            datadate="2018-12-31",
            ts="2019-02-01",
            split=["train", "val", "test"],
            sic="1000",
            price_src="synthetic",
            months_to_default=[10, 20, 40],
            ratio=[2, 3, 4],
            volatility=[1, 2, 3],
            rate=0.03,
        )
    )
    for h in models.H:
        panel[f"y_{h}m"] = (panel.months_to_default <= h).astype(int)
    panel.to_csv(source / "panel.csv.gz", index=False)
    panel[["gvkey", "datadate"]].assign(
        paper_role=["default", "default", "survivor"]
    ).to_csv(source / "paper_sample.csv", index=False)
    pd.DataFrame(
        dict(
            permno=[1, 2, 3], date="2019-01-31", close_idx=1, high_idx=1.1, low_idx=0.9
        )
    ).to_csv(source / "prices_00.csv.gz", index=False)
    data = models.Data(models.build_tensors(source, tmp_path / "tensors"))
    assert data.X["price"].shape == (3, 504, 4)
    assert data.X["fund"].shape == (3, 12, 2)
    assert data.y[0].tolist() == [0, 0, 0, 1, 1, 1]
    assert data.split_paper()["test"].tolist() == [2]


def test_run10_report_from_artificial_chunks(tmp_path):
    cfg = {**full.DEFAULTS, "chunk_rows": 2, "bootstrap_replicates": 3}
    frames = {}
    scores = np.array([0.9, 0.8, 0.2, 0.1])
    for split in full.SPLITS:
        frames[split] = pd.DataFrame(
            dict(
                row_id=list("abcd"),
                gvkey=["one", "one", "two", "two"],
                ts="2015-01-01",
                y=[1, 0, 1, 0],
            )
        )
        for name in full.MODEL_NAMES:
            for a, b, path in full.chunks_for(tmp_path, name, split, len(scores), 2):
                full.atomic_array(path, scores[a:b])
    full.report(tmp_path, frames, cfg)
    report = pd.read_csv(tmp_path / "metrics.csv")
    assert len(report) == 15
    np.testing.assert_allclose(report.roc_auc, 0.75)
    np.testing.assert_allclose(report.pr_auc_AP, (1 + 2 / 3) / 2)
    assert set(report.positive_rows) == {2}
    assert len(pd.read_csv(tmp_path / "paired_differences.csv")) == 24
