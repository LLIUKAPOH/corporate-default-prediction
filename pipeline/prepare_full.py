import hashlib
import io
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

P = Path("data/10")
ROOT = P.parent
D = P / "foundation_full_inputs"
D.mkdir(parents=True, exist_ok=True)
old = P.parent / "09/foundation_12m_inputs"
for f in old.iterdir():
    shutil.copy2(f, D / f.name)
m = json.loads((D / "input_manifest.json").read_text())
cols = m["features"]
archive = Path("data/07.zip")
with zipfile.ZipFile(archive) as z:
    trials = []
    for depth in [1, 2, 3, 4, 6, 12]:
        name = f"trials/fund/depth{depth}.pt"
        item = torch.load(
            io.BytesIO(z.read(name)), map_location="cpu", weights_only=True
        )
        trials.append((item["val_auc"], depth, name, item))
    best = max(trials, key=lambda v: (v[0], -v[1]))
    (D / "tep_fund_selected.pt").write_bytes(z.read(best[2]))
    scales = json.loads(z.read("scalers.json"))["fund"]
    (D / "tep_scaler.json").write_text(json.dumps(scales, indent=2))
    legacy_train = pd.read_csv(
        io.BytesIO(z.read("train_sample.csv.gz")), compression="gzip"
    )
    assert len(legacy_train) == 86745
    selection = {
        "channel": "fund",
        "selection": "max mean validation AUC across six horizons; test never used",
        "depth": best[1],
        "validation_auc_mean": best[0],
        "trials": [{"depth": d, "validation_auc_mean": v} for v, d, _, _ in trials],
        "legacy_train_rows": len(legacy_train),
        "target_output_index": 3,
        "horizons": [3, 6, 9, 12, 24, 36],
    }
(D / "tep_selection.json").write_text(json.dumps(selection, indent=2))
shutil.copy2("korangi/models.py", D / "legacy_K.py")
med = np.asarray(scales["median"], dtype="float32")
iqr = np.asarray(scales["iqr"], dtype="float32")
us = (
    pd.read_csv(
        ROOT / "us/processed/panel.csv.gz",
        usecols=["gvkey", "datadate", "ts"] + cols,
        dtype={"gvkey": str},
        parse_dates=["datadate", "ts"],
    )
    .sort_values(["gvkey", "ts", "datadate"])
    .reset_index(drop=True)
)
ca = (
    pd.read_csv(
        ROOT / "ca/cohort/history_features_usd.csv.gz",
        dtype={"gvkey": str},
        parse_dates=["datadate", "ts"],
    )
    .sort_values(["gvkey", "ts", "datadate"])
    .reset_index(drop=True)
)
checks = {}
for split in ["us_val", "us_test", "ca_test"]:
    meta = pd.read_csv(
        D / (split + ".csv.gz"), dtype={"gvkey": str}, parse_dates=["datadate", "ts"]
    )
    history = ca if split == "ca_test" else us
    key = ["gvkey", "datadate", "ts"]
    assert not history.duplicated(key).any()
    lookup = pd.Series(
        np.arange(len(history)), index=pd.MultiIndex.from_frame(history[key])
    )
    idx = lookup.reindex(pd.MultiIndex.from_frame(meta[key])).to_numpy()
    assert np.isfinite(idx).all()
    idx = idx.astype(int)
    count = history.groupby("gvkey").cumcount().to_numpy()
    off = np.arange(11, -1, -1)
    valid = count[idx, None] >= off
    wi = np.maximum(idx[:, None] - off, 0)
    raw = history[cols].to_numpy(dtype="float32")
    raw[~np.isfinite(raw)] = np.nan
    x = np.lib.format.open_memmap(
        D / (split + "_tep.npy"), mode="w+", dtype="float32", shape=(len(meta), 12, 56)
    )
    for start in range(0, len(meta), 1024):
        end = min(start + 1024, len(meta))
        ix = wi[start:end]
        vv = valid[start:end]
        assert (
            (history.gvkey.to_numpy()[ix] == meta.gvkey.to_numpy()[start:end, None])
            | ~vv
        ).all()
        assert (
            (history.ts.to_numpy()[ix] <= meta.ts.to_numpy()[start:end, None]) | ~vv
        ).all()
        a = raw[ix].copy()
        a[~vv] = np.nan
        miss = ~np.isfinite(a)
        v = np.clip((a - med) / iqr, -6, 6)
        v[miss] = 0
        x[start:end] = np.concatenate([v, miss.astype("float32")], axis=-1)
    assert np.isfinite(x).all()
    x.flush()
    del x
    (D / (split + "_tep_row_ids.json")).write_text(json.dumps(meta.row_id.tolist()))
    checks[split] = {
        "rows": len(meta),
        "same_issuer_history": True,
        "history_ts_not_after_origin": True,
    }
m["tep_comparison"] = {
    **selection,
    "checks": checks,
    "caveats": [
        "Legacy TEP trained on 86745 rows and six horizons, not the new 49944-row 12m-only context.",
        "TEP uses 12-quarter histories; the four tabular methods use current quarter.",
        "US legacy history retains original publication-date imputations and accounting vintage limitations; no claim of fully causal clean historical inputs.",
        "All reported held-out row IDs match the four tabular models exactly.",
    ],
}
m["experiment"] = "10_full_context_49944_with_legacy_TEP"
m["files"] = {
    f.name: hashlib.sha256(f.read_bytes()).hexdigest()
    for f in D.iterdir()
    if f.is_file() and f.name != "input_manifest.json"
}
(D / "input_manifest.json").write_text(json.dumps(m, indent=2))
with zipfile.ZipFile(P / "foundation_full_inputs.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in D.iterdir():
        z.write(f, f.name)
print(selection)
print("Input MB", round((P / "foundation_full_inputs.zip").stat().st_size / 1024**2, 1))
