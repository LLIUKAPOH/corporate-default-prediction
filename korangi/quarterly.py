import gc
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import grouped as Q
from . import models as K


def run(root="data/us/processed", out="outputs/historical/02a_corrected", hours=10):
    assert torch.cuda.is_available(), "Select GPU T4 x2 before running."
    out = Path(out)
    if out.exists():
        raise RuntimeError(
            "Output already exists. Do not run twice in the same session."
        )
    out.mkdir()
    (out / "weights").mkdir()
    (out / "predictions").mkdir()
    (out / "histories").mkdir()
    start = time.time()
    K.set_time_budget(hours)
    completed = []
    metrics = []
    status = "incomplete"
    try:
        meta, raw, wi, valid, cols = Q.prepare(root, K)
        roles = pd.read_csv(
            Q.unique(root, "panel.csv.gz"),
            usecols=["gvkey", "datadate", "split"],
            dtype={"gvkey": str},
            parse_dates=["datadate"],
        )
        meta = meta.merge(
            roles,
            on=["gvkey", "datadate"],
            how="left",
            validate="one_to_one",
            sort=False,
        )
        assert meta.split.isin(["train", "val", "test"]).all()
        assert meta.groupby("gvkey").split.nunique().max() == 1
        sp = {s: np.flatnonzero(meta.split.eq(s)) for s in ["train", "val", "test"]}
        tr, va, te = [sp[s] for s in ["train", "val", "test"]]
        assert all((len(v) > 0 for v in sp.values()))
        meta.to_csv(out / "sample_and_split.csv.gz", index=False)
        y = meta[K.YCOLS].to_numpy(np.float32)
        assert all(
            (np.all((y[v].sum(0) > 0) & (y[v].sum(0) < len(v))) for v in sp.values())
        )
        X = {}
        scalers = {}
        rows = np.unique(wi[tr][valid[tr]])
        for ch, a in raw.items():
            med, iqr = K._robust_fit(a[rows])
            keep = (~np.isfinite(a[rows])).any(0)
            if not valid[tr].all():
                keep[:] = True
            x = np.empty((len(meta), 12, a.shape[1] + int(keep.sum())), np.float32)
            for lo in range(0, len(meta), 2048):
                hi = min(lo + 2048, len(meta))
                v = a[wi[lo:hi]].copy()
                v[~valid[lo:hi]] = np.nan
                z, miss = K._robust_apply(v, med, iqr, 6)
                x[lo:hi] = np.concatenate(
                    [z, miss[:, :, keep].astype(np.float32)], axis=2
                )
            assert np.isfinite(x).all()
            X[ch] = x
            scalers[ch] = {
                "cols": cols[ch],
                "med": med.tolist(),
                "iqr": iqr.tolist(),
                "miss_flags": [c for c, k in zip(cols[ch], keep) if k],
            }
        Q.dump(out / "scalers.json", scalers)
        del raw, roles
        gc.collect()
        protocol = {
            "split": "original paper firm split",
            "channels": ["fund", "mkt", "all_q"],
            "models": ["TEP", "TCN", "LSTM", "NN"],
            "grids": K.GRIDS,
            "defaults": K.DEFAULTS,
            "correction": "Windows sorted by publication ts; scaling and missing flags fitted on training histories only.",
            "selection": "Early stopping on validation BCE; full grid selected by mean validation AUC. Test only after full grid.",
            "limitations": [
                "Original paper sampling and event labels retained.",
                "Accounting vintages not independently verified.",
                "Previously inspected test set; exploratory comparison.",
            ],
            "versions": {
                "torch": torch.__version__,
                "numpy": np.__version__,
                "pandas": pd.__version__,
            },
            "required_model_channel_results": 12,
            "counts": {s: len(v) for s, v in sp.items()},
            "sample_hash": hashlib.sha256(
                meta[["gvkey", "datadate", "split"]].to_csv(index=False).encode()
            ).hexdigest(),
        }
        Q.dump(out / "protocol.json", protocol)
        for ch in ["fund", "mkt", "all_q"]:
            a = (
                np.concatenate([X["fund"], X["mkt"]], axis=2)
                if ch == "all_q"
                else X[ch]
            )
            xt, xv = (a[tr], a[va])
            for name in ["TEP", "TCN", "LSTM", "NN"]:
                configs = K.grid_configs(name)
                tag = f"paper_{ch}_{name}"
                best = -np.inf
                checkpoint = None
                for i, params in enumerate(configs):
                    if not K.time_left_ok():
                        raise TimeoutError(
                            "10-hour budget reached; partial results saved."
                        )
                    K.set_seed(42)
                    t = time.time()
                    print("START", tag, i + 1, "/", len(configs), params, flush=True)
                    model = K.MODELS[name](12, a.shape[2], **params)
                    model, hist = K.fit(
                        model,
                        xt,
                        y[tr],
                        xv,
                        y[va],
                        patience=8,
                        bs=256,
                        opt=params.get("opt", "adam"),
                        max_epochs=100,
                        verbose=False,
                    )
                    Q.dump(out / "histories" / f"{tag}_{i:03d}.json", hist)
                    if not K.time_left_ok():
                        raise TimeoutError(
                            "Active trial interrupted by budget; excluded from final results."
                        )
                    if not hist or not np.isfinite(np.asarray(hist)).all():
                        raise RuntimeError("Invalid training history")
                    pv = K.predict(model, xv)
                    if not np.isfinite(pv).all():
                        raise RuntimeError("Invalid predictions")
                    score = K.auc_report(y[va], pv)
                    row = dict(
                        channel=ch,
                        model=name,
                        trial=i,
                        params=params,
                        epochs=len(hist),
                        minutes=(time.time() - t) / 60,
                        **{"val_" + k: v for k, v in score.items()},
                    )
                    with (out / "trials.jsonl").open("a") as f:
                        f.write(json.dumps(row) + "\n")
                    if score["auc_avg"] > best:
                        best = score["auc_avg"]
                        checkpoint = {
                            "state": {
                                k: v.detach().cpu().clone()
                                for k, v in model.state_dict().items()
                            },
                            "params": params,
                            "T": 12,
                            "F": a.shape[2],
                            "model": name,
                            "channel": ch,
                            "val": score,
                        }
                        torch.save(checkpoint, out / "weights" / f"{tag}.partial.pt")
                    print(
                        "DONE",
                        tag,
                        i + 1,
                        "val_auc",
                        score["auc_avg"],
                        "minutes",
                        row["minutes"],
                        flush=True,
                    )
                    del model, pv
                    gc.collect()
                    torch.cuda.empty_cache()
                assert checkpoint is not None
                model = K.MODELS[name](12, a.shape[2], **checkpoint["params"])
                model.load_state_dict(checkpoint["state"])
                model.to(K.DEV)
                pred = K.predict(model, a[te])
                assert np.isfinite(pred).all()
                score = K.auc_report(y[te], pred)
                frame = meta.iloc[te][["gvkey", "datadate", "ts"] + K.YCOLS].copy()
                for j, h in enumerate(K.H):
                    frame[f"p_{h}m"] = pred[:, j]
                frame.to_csv(out / "predictions" / f"{tag}.csv.gz", index=False)
                (out / "weights" / f"{tag}.partial.pt").replace(
                    out / "weights" / f"{tag}.pt"
                )
                metrics.append(
                    dict(
                        channel=ch,
                        model=name,
                        params=checkpoint["params"],
                        **{"val_" + k: v for k, v in checkpoint["val"].items()},
                        **{"test_" + k: v for k, v in score.items()},
                    )
                )
                pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
                completed.append(tag)
                Q.dump(
                    out / "status.json",
                    {"status": "running", "completed": completed, "required": 12},
                )
                del model, checkpoint, pred
                gc.collect()
                torch.cuda.empty_cache()
            del xt, xv, a
            gc.collect()
        status = "complete"
    except TimeoutError as e:
        Q.dump(out / "error.json", {"error": str(e)})
        print(str(e), flush=True)
    except Exception as e:
        Q.dump(out / "error.json", {"error": repr(e)})
        raise
    finally:
        Q.dump(
            out / "status.json",
            {
                "status": status,
                "completed": completed,
                "completed_count": len(completed),
                "required": 12,
                "elapsed_minutes": (time.time() - start) / 60,
            },
        )
        shutil.make_archive(str(out), "zip", out)
        print("DOWNLOAD", str(out) + ".zip", status, len(completed), "/12", flush=True)
