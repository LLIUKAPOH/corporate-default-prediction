"""CPU temporal baselines; test is evaluated only after validation selection."""

import json
import multiprocessing as mp
import pickle
import time
import traceback
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def job(X, y, tr, va, te, kind, h, out, smoke=False):
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(2)
        out = Path(out)
        best = None
        trials = []
        if kind == "Logit":
            from sklearn.exceptions import ConvergenceWarning
            from sklearn.linear_model import LogisticRegression

            for c in [1.0] if smoke else [0.01, 0.1, 1.0]:
                m = LogisticRegression(
                    C=c, solver="lbfgs", max_iter=1000, random_state=42
                )
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    m.fit(X[tr], y[tr])
                converged = not any(
                    (issubclass(a.category, ConvergenceWarning) for a in w)
                )
                score = roc_auc_score(y[va], m.predict_proba(X[va])[:, 1])
                trials.append(dict(C=c, val_auc=score, converged=converged))
                if converged and (best is None or score > best[0]):
                    best = (score, m, dict(C=c))
        else:
            import xgboost as xgb

            dt = xgb.DMatrix(X[tr], label=y[tr])
            dv = xgb.DMatrix(X[va])
            for depth in [2] if smoke else [2, 3, 4]:
                for lr in [0.1] if smoke else [0.03, 0.1]:
                    params = dict(
                        objective="binary:logistic",
                        tree_method="hist",
                        device="cpu",
                        max_depth=depth,
                        eta=lr,
                        reg_alpha=0.5,
                        seed=42,
                        nthread=2,
                    )
                    model = xgb.train(params, dt, num_boost_round=3 if smoke else 500)
                    for n in [3] if smoke else [50, 100, 250, 500]:
                        score = roc_auc_score(
                            y[va], model.predict(dv, iteration_range=(0, n))
                        )
                        trials.append(dict(depth=depth, lr=lr, trees=n, val_auc=score))
                        if best is None or score > best[0]:
                            best = (
                                score,
                                model[:n],
                                dict(depth=depth, lr=lr, trees=n, reg_alpha=0.5),
                            )
        if best is None:
            raise RuntimeError(
                "No converged candidate; do not report this model as complete"
            )
        score, m, params = best
        if kind == "Logit":
            pred = m.predict_proba(X[te])[:, 1]
            with open(out / "model.pkl", "wb") as f:
                pickle.dump(m, f)
        else:
            pred = m.predict(xgb.DMatrix(X[te]))
            m.save_model(out / "model.ubj")
        np.save(out / "predictions.npy", pred)
        (out / "trials.json").write_text(json.dumps(trials, indent=2))
        (out / "result.json").write_text(
            json.dumps(
                dict(
                    status="complete",
                    horizon=h,
                    model=kind,
                    val_auc=score,
                    test_auc=roc_auc_score(y[te], pred),
                    params=params,
                ),
                indent=2,
            )
        )
    except Exception:
        Path(out, "error.txt").write_text(traceback.format_exc())
        raise


def run(root, out, Q, K, hours=10, smoke=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Output exists; refusing accidental retraining")
    start = time.monotonic()
    deadline = start + hours * 3600
    meta, raw, wi, valid, cols = Q.prepare(root, K)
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
    if smoke:
        sp = {
            k: np.r_[
                v[meta.iloc[v].y_3m.to_numpy() == 1][:10],
                v[meta.iloc[v].y_36m.to_numpy() == 0][:30],
            ]
            for k, v in sp.items()
        }
    tr, va, te = [sp[k] for k in ("train", "val", "test")]
    arrays, scalers = Q.scale_fold(raw, wi, valid, tr, K)
    del raw, wi, valid
    Q.dump(out / "scalers.json", scalers)
    Q.dump(
        out / "protocol.json",
        dict(
            features=cols,
            seed=42,
            window=12,
            split={k: len(v) for k, v in sp.items()},
            budget_hours=hours,
            xgb_grid="depth 2/3/4, eta .03/.1, trees 50/100/250/500, alpha .5",
            logit_C=[0.01, 0.1, 1.0],
            limitations=[
                "Compact new validation-only grid, not original exhaustive search.",
                "Same legacy paper sample and existing labels; accounting vintage quality not verified.",
                "Previously inspected test period: exploratory evaluation.",
                "fund_mkt means concatenated features, not TEP fusion.",
                "No significance claim from a single temporal split.",
            ],
        ),
    )
    for k, v in sp.items():
        meta.iloc[v].to_csv(out / (k + "_sample.csv.gz"), index=False)
    records = []
    stopped = False
    try:
        for kind in ["Logit", "XGB"]:
            for channel in ["fund", "mkt", "fund_mkt"]:
                X = (
                    arrays[channel].reshape(len(meta), -1)
                    if channel != "fund_mkt"
                    else np.concatenate(
                        [arrays[c].reshape(len(meta), -1) for c in ["fund", "mkt"]],
                        axis=1,
                    )
                )
                for h in [3] if smoke else Q.H:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        stopped = True
                        break
                    dest = out / f"{kind}_{channel}_{h}m"
                    dest.mkdir()
                    print(
                        "START",
                        kind,
                        channel,
                        h,
                        "remaining hours",
                        round(remaining / 3600, 2),
                        flush=True,
                    )
                    y = meta[f"y_{h}m"].to_numpy()
                    for ids in [tr, va, te]:
                        assert len(np.unique(y[ids])) == 2
                    proc = mp.get_context("spawn").Process(
                        target=job, args=(X, y, tr, va, te, kind, h, dest, smoke)
                    )
                    proc.start()
                    proc.join(timeout=remaining)
                    if proc.is_alive():
                        proc.terminate()
                        proc.join(20)
                        if proc.is_alive():
                            proc.kill()
                            proc.join()
                        Q.dump(dest / "timeout.json", {"status": "INCOMPLETE_BUDGET"})
                        stopped = True
                        break
                    if proc.exitcode != 0:
                        raise RuntimeError(f"Job failed: {dest}; inspect error.txt")
                    record = json.loads((dest / "result.json").read_text())
                    record["channel"] = channel
                    records.append(record)
                    pd.DataFrame(records).to_csv(out / "results.csv", index=False)
                    print("DONE", record, flush=True)
                del X
                if stopped:
                    break
            if stopped:
                break
    finally:
        Q.dump(
            out / "status.json",
            dict(
                status="complete"
                if len(records) == 36 and (not smoke)
                else "INCOMPLETE_OR_SMOKE",
                completed=len(records),
                required=36,
                elapsed_hours=(time.monotonic() - start) / 3600,
            ),
        )
        with zipfile.ZipFile(
            out.parent / (out.name + ".zip"), "w", zipfile.ZIP_DEFLATED
        ) as z:
            for f in out.rglob("*"):
                if f.is_file():
                    z.write(f, f.relative_to(out))
    return out
