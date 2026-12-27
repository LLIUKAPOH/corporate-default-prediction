"""Independent temporal experiment v1. Existing event labels remain unaudited.
No old tensors, weights, paper sampling, or selected hyperparameters are used.
"""

import hashlib
import itertools
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

H = [3, 6, 9, 12, 24, 36]
Y = [f"y_{h}m" for h in H]
PROTOCOL = dict(
    version="clean_time_v1",
    train_start="1990-01-01",
    train_end="2001-12-31",
    train_labels_end="2004-12-31",
    val_start="2005-01-01",
    val_end="2007-12-31",
    val_labels_end="2010-12-31",
    test_start="2011-01-01",
    test_end="2020-12-31",
    test_labels_end="2023-12-31",
    history=12,
    seed=42,
    sampling="all_eligible_panel_rows",
    label_policy="existing_labels_unchanged_not_independently_verified",
    test_status="previously_inspected_period_not_virgin_holdout",
)


def unique_file(root, name):
    hits = sorted(Path(root).rglob(name))
    if len(hits) != 1:
        raise ValueError(
            f"Expected exactly one {name}, found {hits}. Attach only required input."
        )
    return hits[0]


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def split_indices(meta):
    t = pd.to_datetime(meta.ts)
    mature = t + pd.to_timedelta(36 * 30.4375, unit="D")
    result = {}
    for s in ["train", "val", "test"]:
        mask = t.between(PROTOCOL[s + "_start"], PROTOCOL[s + "_end"])
        mask &= mature <= pd.Timestamp(PROTOCOL[s + "_labels_end"])
        result[s] = np.flatnonzero(mask)
        if not len(result[s]):
            raise ValueError(f"Empty {s}")
    assert mature.iloc[result["train"]].max() < t.iloc[result["val"]].min()
    assert mature.iloc[result["val"]].max() < t.iloc[result["test"]].min()
    return result


def build(root, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    panel = unique_file(root, "panel.csv.gz")
    features = unique_file(root, "features.json")
    spec = json.loads(features.read_text())
    cols = spec["market_firm"] + spec["market_macro"]
    if len(cols) != len(set(cols)):
        raise ValueError("Duplicate features")
    ids = ["gvkey", "datadate", "ts", "ok_period", "ok_mcap", "ok_price", "q_index"]
    df = pd.read_csv(
        panel,
        usecols=ids + Y + cols,
        dtype={"gvkey": str, **{c: "float32" for c in cols}},
        parse_dates=["datadate", "ts"],
    )
    if df[["gvkey", "datadate"]].duplicated().any():
        raise ValueError("Duplicate firm-quarter")
    if df.ts.isna().any():
        raise ValueError("Missing observation date")
    df = df.sort_values(["gvkey", "ts", "datadate"]).reset_index(drop=True)
    eligible = (
        df.ok_period.eq(1) & df.ok_mcap.eq(1) & df.ok_price.eq(1) & df.q_index.ge(3)
    )
    obs = np.flatnonzero(eligible)
    meta = df.loc[obs, ["gvkey", "datadate", "ts"] + Y].reset_index(drop=True)
    sp = split_indices(meta)
    use = np.sort(np.concatenate(list(sp.values())))
    obs = obs[use]
    meta = meta.iloc[use].reset_index(drop=True)
    sp = split_indices(meta)
    y = meta[Y].to_numpy(dtype=np.float32)
    if not np.isin(y, [0, 1]).all() or (np.diff(y, axis=1) < 0).any():
        raise ValueError("Invalid labels")
    for s, ix in sp.items():
        if ((y[ix].sum(0) == 0) | (y[ix].sum(0) == len(ix))).any():
            raise ValueError(f"Single-class horizon: {s}")
    count = df.groupby("gvkey").cumcount().to_numpy()
    offset = np.arange(11, -1, -1)
    valid = count[obs, None] >= offset
    wi = np.maximum(obs[:, None] - offset, 0)
    train_rows = np.unique(wi[sp["train"]][valid[sp["train"]]])
    assert df.ts.iloc[train_rows].max() <= pd.Timestamp(PROTOCOL["train_end"])
    A = df[cols].to_numpy(dtype=np.float32, copy=True)
    A[~np.isfinite(A)] = np.nan
    with np.errstate(invalid="ignore"):
        med = np.nanmedian(A[train_rows], axis=0)
        q1, q3 = np.nanpercentile(A[train_rows], [25, 75], axis=0)
        scale = q3 - q1
        scale = np.where(
            np.isfinite(scale) & (scale > 0), scale, np.nanstd(A[train_rows], axis=0)
        )
    med = np.where(np.isfinite(med), med, 0).astype("float32")
    scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1).astype("float32")
    X = np.lib.format.open_memmap(
        out / "mkt.npy", mode="w+", dtype="float32", shape=(len(obs), 12, 2 * len(cols))
    )
    for start in range(0, len(obs), 4096):
        end = min(start + 4096, len(obs))
        v = valid[start:end]
        raw = A[wi[start:end]].copy()
        raw[~v] = np.nan
        miss = ~np.isfinite(raw)
        z = np.clip((raw - med) / scale, -6, 6)
        z[miss] = 0
        X[start:end, :, : len(cols)] = z
        X[start:end, :, len(cols) :] = miss
    X.flush()
    del X
    np.save(out / "y.npy", y)
    meta["split"] = ""
    for s, ix in sp.items():
        meta.loc[ix, "split"] = s
    meta["row_id"] = meta.gvkey + "|" + meta.datadate.dt.strftime("%Y-%m-%d")
    meta.to_csv(out / "meta.csv.gz", index=False)
    info = dict(
        protocol=PROTOCOL,
        features=cols,
        median=med.tolist(),
        iqr=scale.tolist(),
        panel_sha256=digest(panel),
        features_sha256=digest(features),
        counts={
            s: dict(
                rows=len(ix),
                firms=int(meta.iloc[ix].gvkey.nunique()),
                positives=y[ix].sum(0).astype(int).tolist(),
            )
            for s, ix in sp.items()
        },
        limitations=[
            "Existing event dates, reporting-date imputations and panel eligibility retained.",
            "No historical-vintage accounting audit or censoring audit performed.",
            "Labels assumed observable through 2023-12-31; requires source coverage verification.",
            "Firm overlap across periods is allowed; this tests future observations, not unseen firms.",
        ],
    )
    info["dataset_id"] = hashlib.sha256(
        json.dumps(info, sort_keys=True).encode()
    ).hexdigest()
    (out / "clean_manifest.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info["counts"], indent=2))
    return info


def load(root):
    m = unique_file(root, "clean_manifest.json")
    info = json.loads(m.read_text())
    if info["protocol"] != PROTOCOL:
        raise ValueError("Protocol mismatch")
    meta = pd.read_csv(
        m.parent / "meta.csv.gz", dtype={"gvkey": str}, parse_dates=["datadate", "ts"]
    )
    X = np.load(m.parent / "mkt.npy", mmap_mode="r")
    y = np.load(m.parent / "y.npy")
    sp = split_indices(meta)
    for s, ix in sp.items():
        assert meta.iloc[ix]["split"].eq(s).all()
    return (X, y, meta, sp, info)


def metrics(y, p):
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

    result = {}
    for j, h in enumerate(H):
        for key, fn in [
            ("auc", roc_auc_score),
            ("ap", average_precision_score),
            ("brier", brier_score_loss),
        ]:
            result[f"{key}_{h}m"] = float(fn(y[:, j], p[:, j]))
    result["auc_avg"] = float(np.mean([result[f"auc_{h}m"] for h in H]))
    return result


def save_predictions(meta, ix, y, p, path):
    if p.shape != y.shape or not np.isfinite(p).all():
        raise ValueError("Invalid predictions")
    frame = meta.iloc[ix][["row_id", "gvkey", "datadate", "ts"]].reset_index(drop=True)
    for j, h in enumerate(H):
        frame[f"y_{h}m"] = y[:, j]
        frame[f"p_{h}m"] = p[:, j]
    frame.to_csv(path, index=False)


def run(root, out, kind, K, smoke=False):
    import sklearn
    import torch

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    X, y, meta, sp, info = load(root)
    if smoke:
        for s, ix in sp.items():
            pos = ix[y[ix, 0] == 1][:16]
            neg = ix[y[ix, -1] == 0][:32]
            sp[s] = np.unique(np.r_[pos, neg])
    tr, va, te = [sp[s] for s in ["train", "val", "test"]]
    K.DEADLINE["t"] = None
    K.set_seed(42)
    started = time.time()
    log = []
    versions = dict(
        python=platform.python_version(),
        numpy=np.__version__,
        pandas=pd.__version__,
        torch=torch.__version__,
        sklearn=sklearn.__version__,
    )
    if kind == "TEP":
        best = None
        for layers in [1] if smoke else [1, 2, 3, 4, 6, 12]:
            K.set_seed(42)
            model = K.TEPModel(12, X.shape[2], layers=layers)
            model, hist = K.fit(
                model,
                np.asarray(X[tr]),
                y[tr],
                np.asarray(X[va]),
                y[va],
                max_epochs=1 if smoke else 100,
                patience=8,
                bs=256,
                verbose=False,
            )
            pv = K.predict(model, np.asarray(X[va]))
            score = metrics(y[va], pv)
            log.append(
                dict(
                    layers=layers,
                    epochs_run=len(hist),
                    best_epoch=min(hist, key=lambda a: a[2])[0],
                    validation=score,
                )
            )
            if best is None or score["auc_avg"] > best[0]:
                best = (
                    score["auc_avg"],
                    layers,
                    {
                        k: v.detach().cpu().clone()
                        for k, v in model.state_dict().items()
                    },
                )
            print(log[-1], flush=True)
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        model = K.TEPModel(12, X.shape[2], layers=best[1])
        model.load_state_dict(best[2])
        model.to(K.DEV)
        params = dict(layers=best[1], seed=42)
        torch.save(
            dict(
                state=best[2],
                params=params,
                T=12,
                F=X.shape[2],
                dataset_id=info["dataset_id"],
            ),
            out / "TEP.pt",
        )
        pva = K.predict(model, np.asarray(X[va]))
        pte = K.predict(model, np.asarray(X[te]))
    elif kind == "XGB":
        import xgboost as xgb

        versions["xgboost"] = xgb.__version__
        dtr = xgb.DMatrix(np.asarray(X[tr]).reshape(len(tr), -1))
        dva = xgb.DMatrix(np.asarray(X[va]).reshape(len(va), -1))
        selected = []
        params = []
        grid = (
            [(0.1, 2, 0.1)]
            if smoke
            else list(itertools.product([0.01, 0.1], [2, 3, 4], [0.1, 0.5, 0.9]))
        )
        rounds = [2] if smoke else [50, 100, 250, 500]
        for j, h in enumerate(H):
            dtr.set_label(y[tr, j])
            best = None
            from sklearn.metrics import roc_auc_score

            for lr, depth, alpha in grid:
                prm = dict(
                    objective="binary:logistic",
                    eta=lr,
                    max_depth=depth,
                    alpha=alpha,
                    tree_method="hist",
                    device="cuda" if torch.cuda.is_available() else "cpu",
                    seed=42,
                    nthread=4,
                )
                model = xgb.train(prm, dtr, num_boost_round=max(rounds))
                for n in rounds:
                    score = float(
                        roc_auc_score(
                            y[va, j], model.predict(dva, iteration_range=(0, n))
                        )
                    )
                    log.append(
                        dict(
                            horizon=h,
                            lr=lr,
                            depth=depth,
                            alpha=alpha,
                            rounds=n,
                            val_auc=score,
                        )
                    )
                    if best is None or score > best[0]:
                        best = (score, model, n, log[-1])
            best[1].save_model(out / f"XGB_{h}m.ubj")
            selected.append((best[1], best[2]))
            params.append(best[3])
            print("Selected", best[3], flush=True)
        dte = xgb.DMatrix(np.asarray(X[te]).reshape(len(te), -1))
        pva = np.column_stack(
            [m.predict(dva, iteration_range=(0, n)) for m, n in selected]
        )
        pte = np.column_stack(
            [m.predict(dte, iteration_range=(0, n)) for m, n in selected]
        )
    else:
        raise ValueError(kind)
    save_predictions(meta, va, y[va], pva, out / "validation_predictions.csv.gz")
    save_predictions(meta, te, y[te], pte, out / "test_predictions.csv.gz")
    result = dict(
        model=kind,
        channel="mkt",
        dataset_id=info["dataset_id"],
        protocol=PROTOCOL,
        smoke_test=smoke,
        params=params,
        validation=metrics(y[va], pva),
        test=metrics(y[te], pte),
        minutes=(time.time() - started) / 60,
        versions=versions,
        limitation="One seed; no statistical superiority claim. Existing label quality remains unaudited.",
    )
    (out / "results.json").write_text(json.dumps(result, indent=2))
    (out / "tuning.json").write_text(json.dumps(log, indent=2))
    (out / "clean_manifest.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(result, indent=2))
    return result
