import json
import multiprocessing as mp
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import grouped as Q
from . import models as K
from . import temporal_cpu as C


def run(root, out, smoke=False):
    if smoke:
        raise ValueError("This continuation has no reduced-data mode")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Output not empty")
    m, raw, wi, valid, cols = Q.prepare(root, K)
    panel = pd.read_csv(
        Q.unique(root, "panel.csv.gz"),
        usecols=["gvkey", "datadate", "split", "permno"],
        dtype={"gvkey": str},
        parse_dates=["datadate"],
    )
    m = m.merge(
        panel, on=["gvkey", "datadate"], how="left", validate="one_to_one", sort=False
    )
    assert m["split"].notna().all()
    paper = {k: np.flatnonzero(m["split"].eq(k)) for k in ["train", "val", "test"]}
    assert m.groupby("gvkey")["split"].nunique().max() == 1
    maturity = m.ts + pd.Timedelta(days=36 * 30.4375)
    temporal = {
        "train": np.flatnonzero(
            (m.ts <= pd.Timestamp("2004-12-31"))
            & (maturity < pd.Timestamp("2005-01-01"))
        ),
        "val": np.flatnonzero(
            m.ts.between("2005-01-01", "2007-12-31")
            & (maturity < pd.Timestamp("2011-01-01"))
        ),
        "test": np.flatnonzero(
            m.ts.between("2011-01-01", "2020-12-31")
            & (maturity < pd.Timestamp("2024-01-01"))
        ),
    }
    assert maturity.iloc[temporal["train"]].max() < m.ts.iloc[temporal["val"]].min()
    records = []
    Q.dump(
        out / "protocol.json",
        dict(
            tasks="Continuation only: 01 XGB fund_mkt 36m; 07b price Logit all six horizons",
            price_days=504,
            limitations=[
                "Existing paper sample, labels and accounting vintages retained.",
                "Compact validation-only XGB grid: 6 configurations x 4 tree counts, not full original search.",
                "Logit C selected on validation; nonconverged fits excluded.",
                "Existing test scores inspected previously; exploratory results.",
            ],
        ),
    )
    for block, sp in [("01", paper), ("07b", temporal)]:
        if smoke:
            sp = {
                k: np.r_[
                    v[m.iloc[v].y_3m.to_numpy() == 1][:8],
                    v[m.iloc[v].y_36m.to_numpy() == 0][:24],
                ]
                for k, v in sp.items()
            }
        tr, va, te = [sp[k] for k in ["train", "val", "test"]]
        folder = out / block
        folder.mkdir()
        for k, v in sp.items():
            m.iloc[v].to_csv(folder / (k + "_sample.csv.gz"), index=False)
        scalers = {}
        if block == "01":
            arrays, scalers = Q.scale_fold(raw, wi, valid, tr, K)
        else:
            ids = np.unique(np.concatenate([tr, va, te]))
            sub = m.iloc[ids].reset_index(drop=True)
            tr_local = np.searchsorted(ids, tr)
            arrays = {
                "price": K._price_windows(
                    root,
                    sub,
                    63 if smoke else 504,
                    tr_local,
                    K.DEFAULTS,
                    scalers,
                    chunk=1000,
                )
            }
            tr, va, te = [np.searchsorted(ids, v) for v in [tr, va, te]]
            target_meta = sub
        Q.dump(folder / "scalers.json", scalers)
        for kind in ["XGB"] if block == "01" else ["Logit"]:
            for channel in ["fund_mkt"] if block == "01" else ["price"]:
                X = (
                    np.concatenate([arrays[c] for c in ["fund", "mkt"]], axis=2)
                    if channel == "fund_mkt"
                    else arrays[channel]
                )
                X = X.reshape(len(X), -1).astype(np.float32, copy=False)
                targets = m if block == "01" else target_meta
                for h in [36] if block == "01" else Q.H:
                    dest = folder / f"{kind}_{channel}_{h}m"
                    dest.mkdir()
                    y = targets[f"y_{h}m"].to_numpy()
                    for v in [tr, va, te]:
                        assert len(np.unique(y[v])) == 2
                    print("START", block, kind, channel, h, flush=True)
                    proc = mp.get_context("spawn").Process(
                        target=C.job, args=(X, y, tr, va, te, kind, h, dest, smoke)
                    )
                    proc.start()
                    proc.join()
                    if proc.exitcode != 0:
                        raise RuntimeError(f"Worker failed: {dest}")
                    if not (dest / "result.json").exists():
                        raise RuntimeError(str(dest))
                    row = json.loads((dest / "result.json").read_text())
                    row.update(block=block, channel=channel)
                    records.append(row)
                    pd.DataFrame(records).to_csv(out / "results.csv", index=False)
                    Q.dump(
                        out / "progress.json", dict(completed=len(records), required=7)
                    )
                    archive = out.parent / (out.name + ".zip")
                    temporary = out.parent / (out.name + ".tmp.zip")
                    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as z:
                        for f in out.rglob("*"):
                            if f.is_file():
                                z.write(f, f.relative_to(out))
                    temporary.replace(archive)
                    print("DONE", row, flush=True)
                del X
        del arrays
    Q.dump(out / "complete.json", dict(fits=len(records), required=7, smoke=smoke))
