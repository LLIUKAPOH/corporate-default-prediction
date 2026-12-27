"""Prespecified, paired grouped CV of two TEP channels and their fusion."""

import hashlib
import json
import platform
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

H = [3, 6, 9, 12, 24, 36]
Y = [f"y_{h}m" for h in H]
MODELS = ["fund", "mkt", "fund_mkt"]
SEEDS = [42]
LAYERS = {"fund": 1, "mkt": 4}


def dump(p, x):
    Path(p).write_text(json.dumps(x, indent=2, default=str))


def unique(root, name):
    names = [name, name[:-3]] if name.endswith(".gz") else [name]
    hits = [p for n in names for p in Path(root).rglob(n)]
    if len(hits) != 1:
        raise ValueError(f"{name}: expected one file, found {hits}")
    return hits[0]


def prepare(root, K):
    spec = json.loads(unique(root, "features.json").read_text())
    cols = {
        "fund": spec["fundamental"],
        "mkt": spec["market_firm"] + spec["market_macro"],
    }
    d = pd.read_csv(
        unique(root, "panel.csv.gz"),
        usecols=["gvkey", "datadate", "ts"] + Y + sum(cols.values(), []),
        dtype={"gvkey": str},
        parse_dates=["datadate", "ts"],
    )
    s = pd.read_csv(
        unique(root, "paper_sample.csv"), dtype={"gvkey": str}, parse_dates=["datadate"]
    )
    assert not d.duplicated(["gvkey", "datadate"]).any() and (
        not s.duplicated(["gvkey", "datadate"]).any()
    )
    d = d.sort_values(["gvkey", "datadate"]).reset_index(drop=True)
    pos = (
        d.reset_index()[["index", "gvkey", "datadate"]]
        .merge(s, on=["gvkey", "datadate"], validate="one_to_one")["index"]
        .to_numpy()
    )
    m = d.iloc[pos][["gvkey", "datadate", "ts"] + Y].reset_index(drop=True)
    if len(m) != 182081:
        raise ValueError("Unexpected sample; use original korangi-data.")
    m["fold"] = K.firm_folds(m)
    assert m.groupby("gvkey").fold.nunique().max() == 1
    d = d.sort_values(["gvkey", "ts", "datadate"]).reset_index(drop=True)
    lookup = pd.Series(
        np.arange(len(d)), index=pd.MultiIndex.from_frame(d[["gvkey", "datadate"]])
    )
    ix = lookup.reindex(pd.MultiIndex.from_frame(m[["gvkey", "datadate"]])).to_numpy()
    off = np.arange(11, -1, -1)
    valid = d.groupby("gvkey").cumcount().to_numpy()[ix, None] >= off
    wi = np.maximum(ix[:, None] - off, 0)
    assert not ((d.ts.to_numpy()[wi] > m.ts.to_numpy()[:, None]) & valid).any()
    raw = {c: d[v].to_numpy(dtype=np.float32, copy=True) for c, v in cols.items()}
    for a in raw.values():
        a[~np.isfinite(a)] = np.nan
    return (m, raw, wi, valid, cols)


def scale_fold(raw, wi, valid, tr, K):
    rows = np.unique(wi[tr][valid[tr]])
    arrays = {}
    scalers = {}
    for c, a in raw.items():
        med, iqr = K._robust_fit(a[rows])
        f = a.shape[1]
        x = np.empty((len(wi), 12, 2 * f), dtype=np.float32)
        for start in range(0, len(wi), 2048):
            end = min(start + 2048, len(wi))
            v = a[wi[start:end]].copy()
            v[~valid[start:end]] = np.nan
            z, missing = K._robust_apply(v, med, iqr, 6)
            x[start:end] = np.concatenate([z, missing.astype("float32")], axis=2)
        arrays[c] = x
        scalers[c] = {
            "median": med.tolist(),
            "iqr": iqr.tolist(),
            "missing_flags": "all features, fixed in advance",
        }
    return (arrays, scalers)


def fit_checked(model, xtr, ytr, xva, yva, K, smoke=False, lr=None, patience=8):
    K.DEADLINE["t"] = None
    model, hist = K.fit(
        model,
        xtr,
        ytr,
        xva,
        yva,
        patience=patience,
        bs=256,
        max_epochs=1 if smoke else 100,
        max_minutes=15,
        verbose=True,
        lr=lr,
    )
    best = float("inf")
    wait = 0
    for _, _, loss in hist:
        if not np.isfinite(loss):
            raise ValueError("Nonfinite validation loss")
        if loss < best - 1e-05:
            best = loss
            wait = 0
        else:
            wait += 1
    if not smoke and wait < patience and (len(hist) < 100):
        raise RuntimeError(
            "15-minute per-model limit reached before convergence; no valid comparison produced."
        )
    return (model, hist)


def summarize(out, smoke=False):
    """Corrected paired CV t-test; folds, NOT rows or seeds, are test units."""
    from scipy.stats import t as student_t

    out = Path(out)
    records = []
    for p in sorted(out.glob("fold*/seed*/metrics.json")):
        records += json.loads(p.read_text())
    df = pd.DataFrame(records)
    if df.empty:
        return
    df.to_csv(out / "metrics.csv", index=False)
    df = df[df.fold != "time"].copy()
    df["fold"] = df["fold"].astype(int)
    complete = (
        len(df) == 30
        and (not smoke)
        and df.groupby(["fold", "seed", "model"]).size().eq(1).all()
        and (set(df.fold) == set(range(10)))
        and (set(df.seed) == set(SEEDS))
    )
    dump(
        out / "status.json",
        {
            "status": "complete" if complete else "INCOMPLETE_NO_SIGNIFICANCE_TEST",
            "completed_model_fits": len(df),
            "required_model_fits": 30,
        },
    )
    means = df.groupby(["fold", "model"]).auc_avg.mean().unstack()
    means.to_csv(out / "fold_means_over_seeds.csv")
    if not complete:
        (out / "paired_statistics.csv").unlink(missing_ok=True)
        return
    comparisons = []
    for a, b in [("mkt", "fund"), ("fund_mkt", "fund"), ("fund_mkt", "mkt")]:
        delta = (means[a] - means[b]).to_numpy()
        mean = float(delta.mean())
        se = float(np.sqrt((1 / 10 + 1 / 8) * np.var(delta, ddof=1)))
        p = float(2 * student_t.sf(abs(mean / se), 9)) if se > 0 else 1.0
        margin = float(student_t.ppf(1 - 0.05 / (2 * 3), 9) * se)
        comparisons.append(
            dict(
                model_a=a,
                model_b=b,
                delta_auc=mean,
                corrected_se=se,
                simultaneous_ci_low=mean - margin,
                simultaneous_ci_high=mean + margin,
                p_raw=p,
                degenerate_variance=se == 0,
                winning_folds=int((delta > 0).sum()),
            )
        )
    order = np.argsort([r["p_raw"] for r in comparisons])
    last = 0.0
    for rank, i in enumerate(order):
        last = max(last, min(1.0, (3 - rank) * comparisons[i]["p_raw"]))
        comparisons[i]["p_holm"] = last
        comparisons[i]["significant_005"] = last < 0.05
    tab = pd.DataFrame(comparisons)
    tab.to_csv(out / "paired_statistics.csv", index=False)
    print(
        "\nAPPROXIMATE CORRECTED CV TEST; not temporal validation\n",
        tab.to_string(index=False),
        flush=True,
    )


def run(root, out, K, smoke=False, budget_minutes=150):
    import torch

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(
            "Output directory is not empty. Refusing to overwrite previous runs or retrain accidentally."
        )
    start = time.time()
    meta, raw, wi, valid, cols = prepare(root, K)
    meta.to_csv(out / "sample_and_folds.csv.gz", index=False)
    protocol = dict(
        models=MODELS,
        seeds=SEEDS,
        layers=LAYERS,
        folds=10,
        primary_metric="mean AUC over six horizons",
        selection="legacy depths fund=1, mkt=4; no new hyperparameter search",
        combo="pretrained market frozen, pretrained fundamental fine-tuned with new shared head, lr=1e-4",
        preprocessing="fit independently on each fold training histories; availability-ordered windows",
        features=cols,
        statistics="seed-averaged fold differences; corrected t variance (1/10+1/8)*s2, df9; Holm 3 comparisons",
        limitations=[
            "Approximate CV inference; overlapping training sets and common calendar shocks remain.",
            "Separate purged temporal test included; existing event labels, paper sampling and accounting vintages retained.",
            "Previously selected architectures retained: selection bias is NOT repaired. Multiple preprocessing changes together.",
            "This dataset and earlier test scores have already been inspected; exploratory evidence, not untouched confirmation.",
            "Six horizons share a single seed and are not independent replications.",
        ],
        versions=dict(
            python=platform.python_version(),
            torch=torch.__version__,
            numpy=np.__version__,
            pandas=pd.__version__,
        ),
        sample_hash=hashlib.sha256(
            meta[["gvkey", "datadate", "fold"]].to_csv(index=False).encode()
        ).hexdigest(),
    )
    dump(out / "protocol.json", protocol)
    try:
        for fold in [0, "time"] if smoke else list(range(10)) + ["time"]:
            if fold == "time":
                maturity = meta.ts + pd.Timedelta(days=36 * 30.4375)
                sp = {
                    "train": np.flatnonzero(
                        (meta.ts <= pd.Timestamp("2004-12-31"))
                        & (maturity < pd.Timestamp("2005-01-01"))
                    ),
                    "val": np.flatnonzero(
                        meta.ts.between("2005-01-01", "2007-12-31")
                        & (maturity < pd.Timestamp("2011-01-01"))
                    ),
                    "test": np.flatnonzero(
                        meta.ts.between("2011-01-01", "2020-12-31")
                        & (maturity < pd.Timestamp("2024-01-01"))
                    ),
                }
                assert maturity.iloc[sp["train"]].max() < meta.ts.iloc[sp["val"]].min()
                assert maturity.iloc[sp["val"]].max() < meta.ts.iloc[sp["test"]].min()
            else:
                sp = {
                    "train": np.flatnonzero(~meta.fold.isin([fold, (fold + 1) % 10])),
                    "val": np.flatnonzero(meta.fold.eq((fold + 1) % 10)),
                    "test": np.flatnonzero(meta.fold.eq(fold)),
                }
            if smoke:
                sp = {
                    k: np.r_[
                        v[meta.iloc[v].y_3m.to_numpy() == 1][:8],
                        v[meta.iloc[v].y_36m.to_numpy() == 0][:16],
                    ]
                    for k, v in sp.items()
                }
            tr, va, te = [sp[k] for k in ["train", "val", "test"]]
            X, scalers = scale_fold(raw, wi, valid, tr, K)
            y = meta[Y].to_numpy(dtype=np.float32)
            for ids in sp.values():
                assert np.all((y[ids].sum(0) > 0) & (y[ids].sum(0) < len(ids)))
            fd = out / f"fold{fold}"
            fd.mkdir(exist_ok=True)
            dump(fd / "scalers.json", scalers)
            dump(
                fd / "split.json",
                {
                    k: {
                        "n": len(v),
                        "min_ts": str(meta.ts.iloc[v].min()),
                        "max_ts": str(meta.ts.iloc[v].max()),
                    }
                    for k, v in sp.items()
                },
            )
            for seed in [42] if smoke else SEEDS:
                if (time.time() - start) / 60 >= budget_minutes:
                    raise RuntimeError(
                        "Total budget reached; partial results saved, no full-CV test."
                    )
                sd = fd / f"seed{seed}"
                sd.mkdir(exist_ok=True)
                records = []
                branches = {}
                for channel in ["fund", "mkt"]:
                    if (time.time() - start) / 60 >= budget_minutes:
                        raise RuntimeError(
                            "Total budget reached; partial results saved."
                        )
                    K.set_seed(seed)
                    t0 = time.time()
                    model = K.TEPModel(12, X[channel].shape[2], layers=LAYERS[channel])
                    model, hist = fit_checked(
                        model, X[channel][tr], y[tr], X[channel][va], y[va], K, smoke
                    )
                    branches[channel] = model
                    p = K.predict(model, X[channel][te])
                    score = K.auc_report(y[te], p)
                    records.append(
                        dict(
                            fold=fold,
                            seed=seed,
                            model=channel,
                            minutes=(time.time() - t0) / 60,
                            epochs=len(hist),
                            **score,
                        )
                    )
                    save_model(sd, channel, model, hist, p, meta, te, y, K)
                    dump(sd / "metrics.json", records)
                if (time.time() - start) / 60 >= budget_minutes:
                    raise RuntimeError("Total budget reached; partial results saved.")
                K.set_seed(seed)
                t0 = time.time()
                K.freeze(branches["mkt"], True)
                K.freeze(branches["fund"], False)
                combo = K.Multimodal(branches)
                combo, hist = fit_checked(
                    combo,
                    {c: X[c][tr] for c in X},
                    y[tr],
                    {c: X[c][va] for c in X},
                    y[va],
                    K,
                    smoke,
                    lr=0.0001,
                    patience=5,
                )
                p = K.predict(combo, {c: X[c][te] for c in X})
                score = K.auc_report(y[te], p)
                records.append(
                    dict(
                        fold=fold,
                        seed=seed,
                        model="fund_mkt",
                        minutes=(time.time() - t0) / 60,
                        epochs=len(hist),
                        **score,
                    )
                )
                save_model(sd, "fund_mkt", combo, hist, p, meta, te, y, K)
                dump(sd / "metrics.json", records)
                summarize(out, smoke)
                print(
                    "COMPLETED",
                    fold,
                    seed,
                    "elapsed min",
                    round((time.time() - start) / 60, 1),
                    flush=True,
                )
                del branches, combo, model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            del X
    except Exception as e:
        dump(out / "run_error.json", {"error": str(e)})
        raise
    finally:
        summarize(out, smoke)
        all_records = []
        for metric in out.glob("fold*/seed*/metrics.json"):
            all_records += json.loads(metric.read_text())
        dump(
            out / "run_status.json",
            {
                "status": "complete"
                if len(all_records) == 33
                and (not smoke)
                and (not (out / "run_error.json").exists())
                else "INCOMPLETE_OR_SMOKE",
                "fits": len(all_records),
                "required": 33,
                "elapsed_minutes": (time.time() - start) / 60,
            },
        )
        with zipfile.ZipFile(
            out.parent / (out.name + ".zip"), "w", zipfile.ZIP_DEFLATED
        ) as z:
            for p in out.rglob("*"):
                if p.is_file():
                    z.write(p, p.relative_to(out))
    return out


def save_model(sd, name, model, hist, p, meta, te, y, K):
    import torch

    if not np.isfinite(p).all():
        raise ValueError("Nonfinite predictions")
    frame = meta.iloc[te][["gvkey", "datadate", "ts", "fold"]].reset_index(drop=True)
    for j, h in enumerate(H):
        frame[f"y_{h}m"] = y[te, j]
        frame[f"p_{h}m"] = p[:, j]
    frame.to_csv(sd / (name + "_predictions.csv.gz"), index=False)
    dump(sd / (name + "_history.json"), hist)
    torch.save(
        {
            "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "layers": LAYERS,
            "model": name,
            "T": 12,
        },
        sd / (name + ".pt"),
    )
