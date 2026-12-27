"""One legacy fold, fixed TEP architecture; preprocessing sensitivity experiment."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

H = [3, 6, 9, 12, 24, 36]
Y = [f"y_{h}m" for h in H]
OLD = [
    0.9458841112,
    0.9310942593,
    0.9245275321,
    0.9168335985,
    0.8814482346,
    0.8438962687,
]


def unique(root, name):
    hits = list(Path(root).rglob(name))
    if name.endswith(".csv.gz"):
        hits += list(Path(root).rglob(name[:-3]))
    if len(hits) != 1:
        raise ValueError(f"Attach only korangi-data: {name}: {hits}")
    return hits[0]


def build(root, out, K):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    spec = json.loads(unique(root, "features.json").read_text())
    cols = spec["market_firm"] + spec["market_macro"]
    d = pd.read_csv(
        unique(root, "panel.csv.gz"),
        usecols=["gvkey", "datadate", "ts", "split"] + Y + cols,
        dtype={"gvkey": str},
        parse_dates=["datadate", "ts"],
    )
    d = d.sort_values(["gvkey", "datadate"]).reset_index(drop=True)
    s = pd.read_csv(
        unique(root, "paper_sample.csv"), dtype={"gvkey": str}, parse_dates=["datadate"]
    )
    assert not d.duplicated(["gvkey", "datadate"]).any()
    assert not s.duplicated(["gvkey", "datadate"]).any()
    pos = (
        d.reset_index()[["index", "gvkey", "datadate"]]
        .merge(s, on=["gvkey", "datadate"], validate="one_to_one")["index"]
        .to_numpy()
    )
    meta = d.iloc[pos][["gvkey", "datadate", "ts", "split"] + Y].reset_index(drop=True)
    if len(meta) != 182081:
        raise ValueError("Dataset differs from audited sample; stop comparison.")
    meta["fold"] = K.firm_folds(meta)
    sp = {
        "train": np.flatnonzero(~meta.fold.isin([0, 1])),
        "val": np.flatnonzero(meta.fold.eq(1)),
        "test": np.flatnonzero(meta.fold.eq(0)),
    }
    d = d.sort_values(["gvkey", "ts", "datadate"]).reset_index(drop=True)
    lookup = pd.Series(
        np.arange(len(d)), index=pd.MultiIndex.from_frame(d[["gvkey", "datadate"]])
    )
    ix = lookup.reindex(
        pd.MultiIndex.from_frame(meta[["gvkey", "datadate"]])
    ).to_numpy()
    offset = np.arange(11, -1, -1)
    valid = d.groupby("gvkey").cumcount().to_numpy()[ix, None] >= offset
    wi = np.maximum(ix[:, None] - offset, 0)
    assert not ((d.ts.to_numpy()[wi] > meta.ts.to_numpy()[:, None]) & valid).any()
    train_rows = np.unique(wi[sp["train"]][valid[sp["train"]]])
    assert set(d.iloc[train_rows].gvkey).isdisjoint(set(meta.iloc[sp["test"]].gvkey))
    A = d[cols].to_numpy(dtype=np.float32, copy=True)
    A[~np.isfinite(A)] = np.nan
    med, scale = K._robust_fit(A[train_rows])
    flags = (~np.isfinite(A[train_rows])).any(0)
    if not valid[sp["train"]].all():
        flags[:] = True
    X = np.lib.format.open_memmap(
        out / "mkt.npy",
        mode="w+",
        dtype="float32",
        shape=(len(meta), 12, len(cols) + int(flags.sum())),
    )
    for a in range(0, len(meta), 2048):
        b = min(a + 2048, len(meta))
        raw = A[wi[a:b]].copy()
        raw[~valid[a:b]] = np.nan
        z, miss = K._robust_apply(raw, med, scale, 6)
        X[a:b] = np.concatenate([z, miss[:, :, flags].astype("float32")], axis=2)
    X.flush()
    meta.to_csv(out / "meta.csv.gz", index=False)
    info = dict(
        fold=0,
        layers=4,
        seed=42,
        features=cols,
        flags=flags.tolist(),
        median=med.tolist(),
        scale=scale.tolist(),
        counts={k: len(v) for k, v in sp.items()},
        sample_hash=hashlib.sha256(
            meta[["gvkey", "datadate", "fold"]].to_csv(index=False).encode()
        ).hexdigest(),
        limitations=[
            "Fixed previously selected architecture: not unbiased nested CV.",
            "Existing labels and precomputed accounting features retained.",
            "Comparison changes scaler, missing flags and window chronology together.",
        ],
    )
    (out / "manifest.json").write_text(json.dumps(info, indent=2))
    print(info["counts"], "features", X.shape[-1], flush=True)
    return (X, meta[Y].to_numpy(dtype=np.float32), meta, sp, info)


def train(X, y, meta, sp, info, out, K, smoke=False):
    import torch

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if smoke:
        sp = {
            k: np.r_[v[y[v, 0] == 1][:8], v[y[v, -1] == 0][:16]] for k, v in sp.items()
        }
    tr, va, te = [sp[k] for k in ["train", "val", "test"]]
    K.DEADLINE["t"] = None
    K.set_seed(42)
    model = K.TEPModel(12, X.shape[2], layers=4)
    start = time.time()
    model, hist = K.fit(
        model,
        np.asarray(X[tr]),
        y[tr],
        np.asarray(X[va]),
        y[va],
        patience=8,
        bs=256,
        max_epochs=1 if smoke else 100,
        max_minutes=45,
        verbose=True,
    )
    best = float("inf")
    wait = 0
    for _, _, loss in hist:
        if loss < best - 1e-05:
            best = loss
            wait = 0
        else:
            wait += 1
    complete = not smoke and (wait >= 8 or len(hist) == 100)
    pred = K.predict(model, np.asarray(X[te]))
    score = K.auc_report(y[te], pred)
    comparison = pd.DataFrame(
        {
            "horizon_months": H,
            "old_auc": OLD,
            "new_auc": [score[f"auc_{h}m"] for h in H],
        }
    )
    comparison["delta"] = comparison.new_auc - comparison.old_auc
    comparison.to_csv(out / "comparison.csv", index=False)
    frame = meta.iloc[te][["gvkey", "datadate", "ts"]].reset_index(drop=True)
    for j, h in enumerate(H):
        frame[f"y_{h}m"] = y[te, j]
        frame[f"p_{h}m"] = pred[:, j]
    frame.to_csv(out / "test_predictions.csv.gz", index=False)
    result = dict(
        status="complete" if complete else "INCOMPLETE_DO_NOT_INTERPRET_DELTA",
        smoke=smoke,
        epochs=len(hist),
        minutes=(time.time() - start) / 60,
        old_auc_avg=float(np.mean(OLD)),
        new_auc_avg=score["auc_avg"],
        delta=score["auc_avg"] - float(np.mean(OLD)),
        manifest=info,
        versions=dict(
            torch=torch.__version__, numpy=np.__version__, pandas=pd.__version__
        ),
    )
    (out / "result.json").write_text(json.dumps(result, indent=2))
    (out / "history.json").write_text(json.dumps(hist))
    torch.save(
        dict(state=model.cpu().state_dict(), layers=4, T=12, F=X.shape[2]),
        out / "model.pt",
    )
    print(comparison.to_string(index=False))
    print(json.dumps(result, indent=2))
    return result
