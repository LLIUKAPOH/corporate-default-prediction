"""Inference only. Frozen US 07 weights, unchanged Canadian cohort, atomic resume."""

import gc
import hashlib
import importlib.util
import json
import shutil
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

MODELS = ["fund", "mkt", "price", "price_mkt", "price_mkt_fund"]


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def dump(p, x):
    p = Path(p)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(x, indent=2, ensure_ascii=False, default=str))
    tmp.replace(p)


def archive(out):
    dest = out.parent / "11_canada_07_resume.zip"
    tmp = dest.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for p in out.rglob("*"):
            if p.is_file() and p.suffix != ".tmp":
                z.write(p, p.relative_to(out))
    tmp.replace(dest)


def restore(zpath, out):
    zpath = Path(zpath)
    if zpath.is_dir():
        if not (zpath / "identity.json").is_file():
            raise ValueError("Resume folder must contain identity.json")
        for p in zpath.rglob("*"):
            if p.is_symlink():
                raise ValueError("Unexpected resume symlink")
            if p.is_file():
                target = out / p.relative_to(zpath)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, target)
        return
    with zipfile.ZipFile(zpath) as z:
        for n in z.namelist():
            if Path(n).is_absolute() or ".." in Path(n).parts:
                raise ValueError("Unsafe archive")
        z.extractall(out)


def load_model(root, name, K, device):
    item = torch.load(root / (name + ".pt"), map_location="cpu", weights_only=True)

    def branch(s):
        b = K.TEPModel(s["T"], s["F"], layers=s["layers"])
        b.load_state_dict(s["state"], strict=True)
        return b

    if name in ["fund", "mkt", "price"]:
        model = branch(item)
        channels = [name]
    else:
        model = K.Multimodal({c: branch(s) for c, s in item["branches"].items()})
        model.head.load_state_dict(item["head"], strict=True)
        channels = list(item["branches"])
    return (model.to(device).eval(), channels)


def infer(model, channels, arrays, ids, device, amp=True):
    x = {
        c: torch.as_tensor(
            np.array(arrays[c][ids], dtype=np.float32, copy=True), device=device
        )
        for c in channels
    }
    with (
        torch.inference_mode(),
        torch.autocast(
            device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"
        ),
    ):
        logits = model(x[channels[0]] if len(channels) == 1 else x)
        p = torch.sigmoid(logits.float())[:, 3].cpu().numpy()
    if not np.isfinite(p).all() or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Invalid predictions")
    return p


def score(y, p, weights=None):
    return dict(
        roc_auc=float(roc_auc_score(y, p, sample_weight=weights)),
        AP=float(average_precision_score(y, p, sample_weight=weights)),
    )


def report(root, out, pred):
    meta = pd.read_csv(root / "meta.csv.gz")
    cov = pd.read_csv(root / "coverage.csv.gz")
    ref = pd.read_csv(root / "reference_10_predictions.csv.gz")
    assert meta.row_id.tolist() == ref.row_id.tolist() == cov.row_id.tolist()
    frame = meta[["row_id", "gvkey", "ts", "event_group_id", "y_ccaa_12m"]].copy()
    for name, p in pred.items():
        frame["TEP_" + name] = p
    for name in ["Logit", "XGBoost", "TabICLv2", "KumoTabular"]:
        frame[name] = ref[name]
    frame.to_csv(out / "predictions.csv.gz", index=False)
    columns = ["TEP_" + x for x in MODELS] + [
        "Logit",
        "XGBoost",
        "TabICLv2",
        "KumoTabular",
    ]
    masks = {
        "primary_same_39929": np.ones(len(meta), bool),
        "has_recent_price": cov.observed_price_days.gt(0),
        "complete_price_504": cov.price_full_504.astype(bool),
        "strict_common": cov.strict_common.astype(bool),
    }
    rows = []
    for subset, mask in masks.items():
        s = frame[mask]
        y = s.y_ccaa_12m
        for model in columns:
            r = dict(
                subset=subset,
                model=model,
                rows=len(s),
                firms=s.gvkey.nunique(),
                positive_rows=int(y.sum()),
                event_companies=s.loc[y.eq(1), "gvkey"].nunique(),
            )
            if y.nunique() == 2:
                r.update(score(y, s[model]))
            rows.append(r)
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
    cis = []
    for subset in ["primary_same_39929", "strict_common"]:
        s = frame[masks[subset]].reset_index(drop=True)
        if s.y_ccaa_12m.nunique() != 2:
            continue
        group, categories = pd.factorize(s.gvkey)
        G = len(categories)
        rng = np.random.default_rng(42)
        draws = []
        for b in range(200):
            w = np.bincount(rng.integers(0, G, G), minlength=G)[group]
            if len(np.unique(s.y_ccaa_12m[w > 0])) < 2:
                continue
            draws.append({m: score(s.y_ccaa_12m, s[m], w) for m in columns})
        for a in ["TEP_" + m for m in MODELS]:
            for b in ["XGBoost", "TEP_fund"]:
                if a == b:
                    continue
                for metric in ["roc_auc", "AP"]:
                    v = np.array([d[a][metric] - d[b][metric] for d in draws])
                    lo, hi = np.quantile(v, [0.025, 0.975])
                    cis.append(
                        dict(
                            subset=subset,
                            model_a=a,
                            model_b=b,
                            metric=metric,
                            delta=score(s.y_ccaa_12m, s[a])[metric]
                            - score(s.y_ccaa_12m, s[b])[metric],
                            ci_low=lo,
                            ci_high=hi,
                            replicates=len(v),
                        )
                    )
    pd.DataFrame(cis).to_csv(out / "paired_issuer_bootstrap.csv", index=False)
    delta = np.abs(frame.TEP_fund - ref.TEP_legacy)
    dump(
        out / "previous_fund_consistency.json",
        {
            "max_abs_difference": float(delta.max()),
            "mean_abs_difference": float(delta.mean()),
            "note": "Same saved fundamental model and same input tensor. Small numerical differences depend on GPU/AMP/software.",
        },
    )
    print(
        pd.DataFrame(rows).query("subset=='primary_same_39929'").to_string(index=False),
        flush=True,
    )


def run(root, out, resume_zip="", budget_hours=8.5, smoke_rows=0):
    root = Path(root)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((root / "manifest.json").read_text())
    for name, digest in manifest["files"].items():
        if sha(root / name) != digest:
            raise ValueError("Input checksum mismatch: " + name)
    meta = pd.read_csv(root / "meta.csv.gz")
    N = len(meta)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2)
    identity = {
        "manifest": sha(root / "manifest.json"),
        "runner": sha(__file__),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "smoke_rows": smoke_rows,
        "rows": N,
    }
    if resume_zip:
        if any(out.iterdir()):
            raise ValueError("Use empty output for imported resume")
        restore(resume_zip, out)
    if (out / "identity.json").exists():
        if json.loads((out / "identity.json").read_text()) != identity:
            raise ValueError("Resume code/data/runtime mismatch")
    elif any(out.iterdir()):
        raise ValueError("Unrecognized output directory")
    dump(out / "identity.json", identity)
    dump(out / "protocol.json", manifest)
    sp = importlib.util.spec_from_file_location("legacy_K", root / "legacy_K.py")
    K = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(K)
    arrays = {
        c: np.load(root / (c + ".npy"), mmap_mode="r") for c in ["fund", "mkt", "price"]
    }
    assert all((len(a) == N for a in arrays.values()))
    indices = np.arange(min(N, smoke_rows)) if smoke_rows else np.arange(N)
    chunks = out / "chunks"
    chunks.mkdir(exist_ok=True)
    pred = {}
    start = time.time()
    deadline = start + budget_hours * 3600
    status = "RUNNING"
    try:
        for name in MODELS:
            model, channels = load_model(root, name, K, device)
            p = np.empty(len(indices), np.float32)
            for lo in range(0, len(indices), 128):
                ids = indices[lo : lo + 128]
                path = chunks / f"{name}_{lo:06d}.npy"
                check = path.with_suffix(".json")
                if path.exists() and check.exists():
                    rec = json.loads(check.read_text())
                    if (
                        sha(path) != rec["sha256"]
                        or rec["row_ids"] != meta.iloc[ids].row_id.tolist()
                    ):
                        raise ValueError("Corrupt/misaligned resume chunk")
                    q = np.load(path, allow_pickle=False)
                else:
                    if time.time() > deadline:
                        raise TimeoutError("Session budget; saved chunks reusable")
                    bs = 16 if "price" in channels else 256
                    q = np.concatenate(
                        [
                            infer(model, channels, arrays, ids[s : s + bs], device)
                            for s in range(0, len(ids), bs)
                        ]
                    )
                    tmp = path.with_suffix(".tmp")
                    with tmp.open("wb") as f:
                        np.save(f, q, allow_pickle=False)
                    tmp.replace(path)
                    dump(
                        check,
                        {
                            "sha256": sha(path),
                            "row_ids": meta.iloc[ids].row_id.tolist(),
                        },
                    )
                assert q.shape == (len(ids),) and np.isfinite(q).all()
                p[lo : lo + len(ids)] = q
                if lo % 1024 == 0:
                    print(
                        name,
                        min(lo + 128, len(indices)),
                        "/",
                        len(indices),
                        round((time.time() - start) / 60, 1),
                        "min",
                        flush=True,
                    )
                    dump(
                        out / "status.json",
                        dict(
                            status=status,
                            model=name,
                            rows_done=min(lo + 128, len(indices)),
                            completed_models=list(pred),
                        ),
                    )
                    archive(out)
            pred[name] = p
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            archive(out)
        if not smoke_rows:
            report(root, out, pred)
        else:
            dump(
                out / "smoke_predictions.json", {k: v.tolist() for k, v in pred.items()}
            )
        status = "SMOKE_COMPLETE" if smoke_rows else "COMPLETE"
        (out / "last_error.json").unlink(missing_ok=True)
    except TimeoutError as e:
        status = "INCOMPLETE_BUDGET"
        dump(out / "last_error.json", {"error": str(e)})
    except Exception as e:
        status = "ERROR"
        dump(out / "last_error.json", {"error": repr(e)})
        raise
    finally:
        dump(
            out / "status.json",
            dict(
                status=status,
                completed_models=list(pred),
                rows=len(indices),
                elapsed_minutes=(time.time() - start) / 60,
            ),
        )
        archive(out)
        print("DOWNLOAD", out.parent / "11_canada_07_resume.zip", status, flush=True)
    return pred
