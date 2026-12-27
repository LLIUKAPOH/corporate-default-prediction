"""Fresh temporal depth search; no legacy weights; test only after training."""

import gc
import hashlib
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import grouped as Q
from . import models as K

DEPTHS = [1, 2, 3, 4, 6, 12]
CHANNELS = ["fund", "mkt", "price"]
SPEC = dict(
    version=1,
    depths=DEPTHS,
    channels=CHANNELS,
    seed=42,
    M=72,
    price_days=504,
    selection="fresh temporal train; validation BCE early stopping; mean validation AUC selects depth",
    fusion="freeze price, train mkt; then freeze price/mkt, train fund",
    limitations=[
        "Previously inspected test remains exploratory.",
        "M=72, window=504 and fusion regime are fixed design choices, not newly optimized.",
        "Existing sample, labels and accounting vintages retained.",
    ],
)


def splits(m):
    maturity = m.ts + pd.Timedelta(days=36 * 30.4375)
    sp = {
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
    tr, va, te = [sp[k] for k in ["train", "val", "test"]]
    assert len(tr) and len(va) and len(te)
    assert maturity.iloc[tr].max() < m.ts.iloc[va].min()
    assert maturity.iloc[va].max() < m.ts.iloc[te].min()
    assert len(np.unique(np.concatenate([tr, va, te]))) == len(tr) + len(va) + len(te)
    return sp


def choose(trials):
    if len(trials) != len(DEPTHS) or {x["layers"] for x in trials} != set(DEPTHS):
        raise ValueError("Incomplete depth grid")
    if not all((np.isfinite(x["val_auc"]) for x in trials)):
        raise ValueError("Nonfinite validation score")
    return max(trials, key=lambda x: (x["val_auc"], -DEPTHS.index(x["layers"])))


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def checkpoint(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def fit(model, xt, yt, xv, yv, deadline, patience=8, lr=None, bs=256):
    if time.time() >= deadline:
        raise TimeoutError("Session budget reached")
    K.DEADLINE["t"] = deadline
    model, hist = K.fit(
        model,
        xt,
        yt,
        xv,
        yv,
        patience=patience,
        lr=lr,
        bs=bs,
        max_epochs=100,
        max_minutes=None,
        verbose=True,
    )
    if time.time() >= deadline:
        raise TimeoutError("Interrupted trial will be rerun on resume")
    if not hist or not np.isfinite(np.asarray(hist)).all():
        raise ValueError("Invalid history")
    best = float("inf")
    wait = 0
    for _, _, loss in hist:
        if loss < best - 1e-05:
            best = loss
            wait = 0
        else:
            wait += 1
    if len(hist) < 100 and wait < patience:
        raise RuntimeError("Trial did not finish")
    return (model, hist)


def archive(out):
    tmp = out.parent / (out.name + ".tmp.zip")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in out.rglob("*"):
            if f.is_file() and f.suffix != ".tmp":
                z.write(f, f.relative_to(out))
    tmp.replace(out.parent / (out.name + ".zip"))


def restore(out, path):
    with zipfile.ZipFile(path) as z:
        for n in z.namelist():
            p = Path(n)
            if p.is_absolute() or ".." in p.parts:
                raise ValueError("Unsafe archive path")
        if json.loads(z.read("protocol.json")) != SPEC:
            raise ValueError("Resume protocol mismatch")
        z.extractall(out)


def make_branch(item):
    b = K.TEPModel(item["T"], item["F"], layers=item["layers"])
    b.load_state_dict(item["state"])
    return b.to(K.DEV)


def tune(channel, a, ytr, yva, tr, va, out, deadline, persist):
    folder = out / "trials" / channel
    folder.mkdir(parents=True, exist_ok=True)
    xt, xv = (a[tr], a[va])
    trials = []
    for depth in DEPTHS:
        path = folder / f"depth{depth}.pt"
        if path.exists():
            item = load(path)
        else:
            K.set_seed(42)
            t = time.time()
            print("TUNE", channel, depth, flush=True)
            b = K.TEPModel(a.shape[1], a.shape[2], layers=depth)
            b, hist = fit(
                b, xt, ytr, xv, yva, deadline, bs=64 if channel == "price" else 256
            )
            pv = K.predict(b, xv)
            score = K.auc_report(yva, pv)["auc_avg"]
            if not np.isfinite(pv).all() or not np.isfinite(score):
                raise ValueError("Invalid validation prediction")
            item = dict(
                channel=channel,
                layers=depth,
                T=a.shape[1],
                F=a.shape[2],
                state=cpu_state(b),
                val_auc=float(score),
                history=hist,
                minutes=(time.time() - t) / 60,
            )
            checkpoint(path, item)
            del b, pv
            gc.collect()
            torch.cuda.empty_cache()
            persist()
        if item["layers"] != depth or item["channel"] != channel:
            raise ValueError("Trial identity mismatch")
        trials.append({k: v for k, v in item.items() if k != "state"})
        del item
    best = choose(trials)
    Q.dump(out / (channel + "_trials.json"), trials)
    return load(folder / f"depth{best['layers']}.pt")


def run(root, out, resume_zip="", hours=9.5):
    if not torch.cuda.is_available():
        raise RuntimeError("Enable GPU")
    out = Path(out)
    if out.exists():
        raise ValueError("Output exists; use fresh session with explicit resume ZIP")
    out.mkdir(parents=True)
    start = time.time()
    deadline = start + hours * 3600
    status = "INCOMPLETE"
    metrics = []
    if resume_zip:
        restore(out, resume_zip)
    Q.dump(out / "protocol.json", SPEC)

    def persist():
        Q.dump(
            out / "status.json",
            dict(
                status=status,
                completed_trials=len(list(out.glob("trials/*/depth*.pt"))),
                required_trials=18,
                completed_fusion=len(list(out.glob("fusion_*.pt"))),
                required_fusion=2,
                completed_results=len(metrics),
                required_results=5,
                session_hours=(time.time() - start) / 3600,
            ),
        )
        archive(out)

    try:
        m, raw, wi, valid, cols = Q.prepare(root, K)
        sp = splits(m)
        tr, va, te = [sp[k] for k in ["train", "val", "test"]]
        assert [len(tr), len(va), len(te)] == [86745, 14756, 49469]
        X, scalers = Q.scale_fold(raw, wi, valid, tr, K)
        del raw, wi, valid
        gc.collect()
        panel = pd.read_csv(
            Q.unique(root, "panel.csv.gz"),
            usecols=["gvkey", "datadate", "permno"],
            dtype={"gvkey": str},
            parse_dates=["datadate"],
        )
        m = m.merge(
            panel,
            on=["gvkey", "datadate"],
            how="left",
            sort=False,
            validate="one_to_one",
        )
        del panel
        ids = np.unique(np.concatenate([tr, va, te]))
        m = m.iloc[ids].reset_index(drop=True)
        tr, va, te = [np.searchsorted(ids, v) for v in [tr, va, te]]
        X = {c: a[ids] for c, a in X.items()}
        X["price"] = K._price_windows(root, m, 504, tr, K.DEFAULTS, scalers, chunk=1000)
        if not np.any(X["price"][tr, :, -1] == 0):
            raise ValueError("No observed training prices")
        digest = hashlib.sha256(m.to_csv(index=False).encode())
        for v in [tr, va, te]:
            digest.update(v.tobytes())
        for c in CHANNELS:
            for lo in range(0, len(m), 1024):
                digest.update(X[c][lo : lo + 1024].tobytes())
        for mod in [K, Q]:
            digest.update(Path(mod.__file__).read_bytes())
        digest.update(Path(__file__).read_bytes())
        fingerprint = digest.hexdigest()
        identity = out / "identity.json"
        if resume_zip and (not identity.exists()):
            raise ValueError("Resume identity missing")
        if (
            identity.exists()
            and json.loads(identity.read_text())["sha256"] != fingerprint
        ):
            raise ValueError("Resume data/code mismatch")
        Q.dump(identity, {"sha256": fingerprint})
        Q.dump(out / "scalers.json", scalers)
        for k, v in zip(["train", "val", "test"], [tr, va, te]):
            m.iloc[v].to_csv(out / (k + "_sample.csv.gz"), index=False)
        y = m[Q.Y].to_numpy(dtype=np.float32)
        for v in [tr, va]:
            assert ((y[v].sum(0) > 0) & (y[v].sum(0) < len(v))).all()
        selected = {
            c: tune(c, X[c], y[tr], y[va], tr, va, out, deadline, persist)
            for c in CHANNELS
        }
        Q.dump(
            out / "selected.json",
            {
                c: {k: v for k, v in s.items() if k in ["layers", "val_auc", "T", "F"]}
                for c, s in selected.items()
            },
        )
        for stage, active, trainable in [
            ("price_mkt", ["price", "mkt"], "mkt"),
            ("price_mkt_fund", ["price", "mkt", "fund"], "fund"),
        ]:
            path = out / f"fusion_{stage}.pt"
            if path.exists():
                continue
            if time.time() >= deadline:
                raise TimeoutError("Budget before fusion")
            prior = load(out / "fusion_price_mkt.pt") if trainable == "fund" else None
            items = {
                c: prior["branches"][c]
                if prior and c in prior["branches"]
                else selected[c]
                for c in active
            }
            branches = {c: make_branch(s) for c, s in items.items()}
            xt = {}
            xv = {}
            mods = {}
            for c, b in branches.items():
                if c == trainable:
                    mods[c] = b
                    xt[c] = X[c][tr]
                    xv[c] = X[c][va]
                else:
                    K.freeze(b, True)
                    mods[c] = K.CachedEnc(b.hid)
                    xt[c] = K._pooled(b, X[c][tr])
                    xv[c] = K._pooled(b, X[c][va])
            K.set_seed(42)
            model = K.Multimodal(mods)
            if prior:
                model.head.load_state_dict(prior["head"])
            model, hist = fit(
                model, xt, y[tr], xv, y[va], deadline, patience=5, lr=0.0001
            )
            saved = {
                c: {
                    **{k: v for k, v in items[c].items() if k != "state"},
                    "state": cpu_state(b),
                }
                for c, b in branches.items()
            }
            checkpoint(
                path, dict(branches=saved, head=cpu_state(model.head), history=hist)
            )
            del model, branches, mods, xt, xv, items, saved, prior
            gc.collect()
            torch.cuda.empty_cache()
            persist()
        for name in CHANNELS + ["price_mkt", "price_mkt_fund"]:
            if time.time() >= deadline:
                raise TimeoutError("Budget before evaluation; resume saved fits")
            if name in selected:
                model = make_branch(selected[name])
                xte = X[name][te]
            else:
                item = load(out / f"fusion_{name}.pt")
                br = {c: make_branch(s) for c, s in item["branches"].items()}
                model = K.Multimodal(br).to(K.DEV)
                model.head.load_state_dict(item["head"])
                xte = {c: X[c][te] for c in br}
            pred = K.predict(model, xte)
            if not np.isfinite(pred).all():
                raise ValueError("Invalid test prediction")
            frame = m.iloc[te][["gvkey", "datadate", "ts"] + Q.Y].copy()
            for j, h in enumerate(Q.H):
                frame[f"p_{h}m"] = pred[:, j]
            frame.to_csv(out / (name + "_predictions.csv.gz"), index=False)
            metrics.append(dict(model=name, **K.auc_report(y[te], pred)))
            pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
            del model, xte, pred
            gc.collect()
            torch.cuda.empty_cache()
            persist()
        status = "complete"
    except TimeoutError as e:
        status = "INCOMPLETE_BUDGET"
        Q.dump(out / "last_error.json", {"error": str(e)})
        print(str(e), flush=True)
    except Exception as e:
        status = "ERROR"
        Q.dump(out / "last_error.json", {"error": repr(e)})
        raise
    finally:
        persist()
        print("DOWNLOAD", str(out) + ".zip", status, flush=True)
