"""Fixed, paired 12-month temporal US / external Canadian evaluation.
Test labels enter integrity checks and final reporting only; never model fitting or selection.
"""

import hashlib
import importlib.metadata as im
import json
import os
import random
import shutil
import time
import traceback
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = [
    "actlct",
    "apsale",
    "cashat",
    "chat",
    "chlct",
    "ebitdp_at",
    "ebitat",
    "ebitsale",
    "fat",
    "invchinvt",
    "invtsale",
    "lctch_at",
    "lctat",
    "lctlt",
    "lctsale",
    "ltat",
    "log_at",
    "log_sale",
    "niat",
    "nisale",
    "oiadpat",
    "oiadpsale",
    "qalct",
    "reat",
    "relct",
    "saleat",
    "seqat",
    "wcapat",
]
EXPECTED_TRAIN_ROWS = 49944
FOUNDATIONS = ["TabICLv2", "KumoTabular"]
MODEL_NAMES = ["Logit", "XGBoost", "TabICLv2", "KumoTabular", "TEP_legacy"]
SPLITS = ["us_val", "us_test", "ca_test"]
EXPECTED_WEIGHT_HASHES = {
    "TabICLv2": "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0",
    "KumoTabular": "cc21484316949641cc3d65a7bb6c36cdea854cc569435755ff23b850018ec613",
}
DEFAULTS = dict(
    seed=42,
    context_rows=49944,
    estimators=2,
    chunk_rows=256,
    bootstrap_replicates=200,
    budget_hours=8.5,
    reserve_minutes=15,
    kumo_size="large",
    tabicl_revision="4dcd344ece2c00be9e831fdd35bed57b5ad83e19",
    kumo_revision="c5893d418e162b9f841ae179dc767afefff73831",
)


def digest(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), default=str)


def write_json(p, x):
    p = Path(p)
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(x, indent=2, default=str))
    os.replace(tmp, p)


def atomic_array(p, a):
    p = Path(p)
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_name(p.name + ".tmp")
    with tmp.open("wb") as f:
        np.save(f, a, allow_pickle=False)
    os.replace(tmp, p)
    write_json(p.with_suffix(".json"), dict(sha256=digest(p), shape=list(a.shape)))


def read_chunk(p, n):
    p = Path(p)
    if not p.exists() or not p.with_suffix(".json").exists():
        return None
    m = json.loads(p.with_suffix(".json").read_text())
    if digest(p) != m["sha256"]:
        raise ValueError("Damaged checkpoint: " + str(p))
    a = np.load(p, allow_pickle=False)
    if a.shape != (n,) or not np.isfinite(a).all() or (a < 0).any() or (a > 1).any():
        raise ValueError("Invalid probabilities: " + str(p))
    return a


def safe_extract(archive, dest):
    dest = Path(dest).resolve()
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            target = (dest / info.filename).resolve()
            if not target.is_relative_to(dest):
                raise ValueError("Unsafe ZIP path")
            if info.file_size > 2000000000:
                raise ValueError("Unexpected checkpoint size")
        z.extractall(dest)


def package(out):
    out = Path(out)
    target = out.parent / "10_full_train_resume.zip"
    tmp = target.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file() and (not p.name.endswith(".tmp")):
                z.write(p, p.relative_to(out))
    os.replace(tmp, target)
    return target


def load_inputs(root):
    root = Path(root)
    m = json.loads((root / "input_manifest.json").read_text())
    if m["features"] != FEATURES:
        raise ValueError(
            "Feature whitelist/order mismatch; identifiers and targets are forbidden"
        )
    for name, h in m["files"].items():
        if digest(root / name) != h:
            raise ValueError("Input hash mismatch: " + name)
    frames = {}
    for name in ["us_train"] + SPLITS:
        d = pd.read_csv(root / (name + ".csv.gz"), dtype={"gvkey": str, "row_id": str})
        for c in [
            "ts",
            "horizon_end",
            "feature_available_at",
            "observation_end",
            "event_date",
            "censor_date",
        ]:
            if c in d:
                d[c] = pd.to_datetime(d[c], errors="raise")
        if d.row_id.duplicated().any() or not set(d.y.unique()) <= {0, 1}:
            raise ValueError("Invalid identifiers/labels")
        if name.startswith("us"):
            assert d.feature_available_at.le(d.ts).all()
            assert (
                d.loc[d.y.eq(0), "horizon_end"]
                .le(d.loc[d.y.eq(0), "observation_end"])
                .all()
            )
        else:
            assert (
                d.loc[d.y.eq(0), "horizon_end"]
                .le(d.loc[d.y.eq(0), "censor_date"])
                .all()
            )
            assert d.loc[d.y.eq(1), "event_date"].gt(d.loc[d.y.eq(1), "ts"]).all()
            assert (
                d.loc[d.y.eq(1), "event_date"].le(d.loc[d.y.eq(1), "horizon_end"]).all()
            )
        frames[name] = d
    assert frames["us_train"].horizon_end.max() < frames["us_val"].ts.min()
    assert frames["us_val"].horizon_end.max() < frames["us_test"].ts.min()
    assert frames["us_train"].horizon_end.max() < frames["ca_test"].ts.min()
    us = set(pd.concat([frames[x] for x in ["us_train", "us_val", "us_test"]]).gvkey)
    assert not us & set(frames["ca_test"].gvkey)
    for a, b in [
        ("us_train", "us_val"),
        ("us_train", "us_test"),
        ("us_val", "us_test"),
    ]:
        assert not set(frames[a].row_id) & set(frames[b].row_id)
    return (m, frames)


def select_context(y, n, seed):
    ids = np.sort(
        np.random.default_rng(seed).choice(len(y), min(n, len(y)), replace=False)
    )
    if len(np.unique(y[ids])) != 2:
        raise ValueError("Context lacks one class; do not run this experiment")
    return ids


def preprocess_fit(a):
    a = np.asarray(a, dtype=np.float64)
    a = np.where(np.isfinite(a), a, np.nan)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(a, axis=0)
        q = np.nanpercentile(a, [25, 75], axis=0)
    med = np.nan_to_num(med)
    scale = q[1] - q[0]
    scale = np.where(np.isfinite(scale) & (scale > 1e-12), scale, 1.0)
    return (med, scale)


def preprocess_apply(a, med, scale):
    a = np.asarray(a, dtype=np.float64)
    missing = ~np.isfinite(a)
    with np.errstate(over="ignore", invalid="ignore"):
        z = np.clip((a - med) / scale, -6, 6)
    z[missing] = 0
    return np.concatenate([z, missing.astype(float)], axis=1).astype("float32")


def download_weights(cache, cfg):
    from huggingface_hub import hf_hub_download

    paths = {}
    for key, repo, filename, rev in [
        (
            "TabICLv2",
            "jingang/TabICL",
            "tabicl-classifier-v2-20260212.ckpt",
            cfg["tabicl_revision"],
        ),
        (
            "KumoTabular",
            "nvidia/Kumo-Tabular",
            cfg["kumo_size"] + "/classifier.pt",
            cfg["kumo_revision"],
        ),
    ]:
        print("WEIGHTS", key, flush=True)
        paths[key] = hf_hub_download(
            repo_id=repo, filename=filename, revision=rev, cache_dir=cache
        )
    return paths


class Foundation:
    def __init__(self, name, weights, cfg, device):
        self.name = name
        self.weights = weights
        self.cfg = cfg
        self.device = device

    def fit(self, x, y):
        import torch

        torch.manual_seed(self.cfg["seed"])
        np.random.seed(self.cfg["seed"])
        random.seed(self.cfg["seed"])
        if self.name == "TabICLv2":
            from tabicl import TabICLClassifier

            self.model = TabICLClassifier(
                n_estimators=self.cfg["estimators"],
                batch_size=1,
                kv_cache=True,
                model_path=self.weights,
                allow_auto_download=False,
                device=self.device,
                random_state=self.cfg["seed"],
                n_jobs=2,
                use_amp=self.device == "cuda",
                use_fa3=False,
                verbose=False,
            )
            self.model.fit(x, y)
            assert list(self.model.classes_) == [0, 1]
        else:
            import sdm

            self.sdm = sdm
            self.model = sdm.models.KumoTabular(
                task="classification",
                size=self.cfg["kumo_size"],
                pretrained=False,
                device=self.device,
            )
            state = torch.load(
                self.weights, map_location=self.device, weights_only=True
            )
            assert len(self.model.models) == 1
            next(iter(self.model.models.values())).load_state_dict(state, strict=True)
            del state
            self.model.eval()
            frame = pd.DataFrame(x, columns=[f"f{i}" for i in range(x.shape[1])])
            frame["target"] = y
            table = sdm.TableTensor.from_pandas(
                df=frame,
                stypes=sdm.infer_stypes(frame, overrides={"target": "categorical"}),
                device=self.device,
            )
            with (
                torch.inference_mode(),
                torch.autocast(
                    self.device, dtype=torch.float16, enabled=self.device == "cuda"
                ),
            ):
                self.model.fit(
                    table.drop_columns("target"),
                    table[:, "target"],
                    num_estimators=self.cfg["estimators"],
                    estimator_batch_size=1,
                    generator=torch.Generator(device=self.device).manual_seed(
                        self.cfg["seed"]
                    ),
                )
        return self

    def predict(self, x):
        import torch

        if self.name == "TabICLv2":
            return self.model.predict_proba(x)[:, 1]
        frame = pd.DataFrame(x, columns=[f"f{i}" for i in range(x.shape[1])])
        table = self.sdm.TableTensor.from_pandas(
            df=frame, stypes=self.sdm.infer_stypes(frame), device=self.device
        )
        with (
            torch.inference_mode(),
            torch.autocast(
                self.device, dtype=torch.float16, enabled=self.device == "cuda"
            ),
        ):
            p = self.model.predict(table).cpu().to_pandas()
        columns = {str(c): c for c in p.columns}
        if "1" not in columns:
            raise ValueError(
                "Unexpected Kumo probability columns: " + str(list(p.columns))
            )
        return p[columns["1"]].to_numpy()


class LegacyTEP:
    def __init__(self, root, frames, device):
        import importlib.util

        import torch

        self.device = device
        root = Path(root)
        spec = importlib.util.spec_from_file_location(
            "legacy_tep_K", root / "legacy_K.py"
        )
        K = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(K)
        item = torch.load(
            root / "tep_fund_selected.pt", map_location="cpu", weights_only=True
        )
        selected = json.loads((root / "tep_selection.json").read_text())
        assert item["channel"] == "fund" and item["layers"] == selected["depth"]
        self.model = K.TEPModel(item["T"], item["F"], layers=item["layers"])
        self.model.load_state_dict(item["state"], strict=True)
        self.model.to(device).eval()
        self.arrays = {}
        for split in SPLITS:
            ids = json.loads((root / (split + "_tep_row_ids.json")).read_text())
            if ids != frames[split].row_id.tolist():
                raise ValueError("TEP row alignment mismatch")
            a = np.load(root / (split + "_tep.npy"), mmap_mode="r")
            assert a.shape == (len(ids), item["T"], item["F"])
            self.arrays[split] = a

    def predict_rows(self, split, start, end):
        import torch

        x = torch.as_tensor(np.array(self.arrays[split][start:end]), device=self.device)
        with (
            torch.inference_mode(),
            torch.autocast(
                self.device, dtype=torch.float16, enabled=self.device == "cuda"
            ),
        ):
            probabilities = torch.sigmoid(self.model(x).float())[:, 3]
        return probabilities.cpu().numpy()


def preflight_all(x, y, query, paths, cfg, device, out, budget):
    """Both full contexts must fit/predict before any full baseline or held-out pass.
    A failed memory test never falls back to a smaller training sample.
    """
    import gc

    import psutil
    import torch

    report = {
        "status": "RUNNING",
        "context_rows": len(x),
        "query_rows": len(query),
        "models": {},
    }
    for name in FOUNDATIONS:
        budget()
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        model = None
        record = {"context_rows": len(x), "query_rows": len(query)}
        try:
            if device == "cuda":
                free, total = torch.cuda.mem_get_info()
                record.update(
                    gpu=torch.cuda.get_device_name(0),
                    free_before_bytes=free,
                    total_bytes=total,
                )
            print("MEMORY PREFLIGHT", name, "FULL context:", len(x), flush=True)
            model = Foundation(name, paths[name], cfg, device).fit(x, y)
            if device == "cuda":
                torch.cuda.synchronize()
            record["fit_seconds"] = time.monotonic() - started
            t = time.monotonic()
            p = np.asarray(model.predict(query))
            if device == "cuda":
                torch.cuda.synchronize()
            assert (
                p.shape == (len(query),)
                and np.isfinite(p).all()
                and (p >= 0).all()
                and (p <= 1).all()
            )
            record["query_seconds"] = time.monotonic() - t
            record["status"] = "PASS"
            if device == "cuda":
                record.update(
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                )
            record["host_rss_bytes"] = psutil.Process().memory_info().rss
        except BaseException as exc:
            record.update(status="FAILED", error=type(exc).__name__ + ": " + str(exc))
            report["models"][name] = record
            report["status"] = "FAILED_NO_FULL_RUN"
            write_json(out / "memory_preflight.json", report)
            package(out)
            raise
        finally:
            del model
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
        report["models"][name] = record
        write_json(out / "memory_preflight.json", report)
        package(out)
        print(name, record, flush=True)
    report["status"] = "PASS"
    write_json(out / "memory_preflight.json", report)
    package(out)


class BudgetStop(Exception):
    pass


def fit_baseline(name, x, y, xv, yv, out):
    import warnings

    import joblib
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from xgboost import XGBClassifier

    p = out / "baselines" / f"{name}.joblib"
    p.parent.mkdir(exist_ok=True)
    if p.exists() and p.with_suffix(".json").exists():
        record = json.loads(p.with_suffix(".json").read_text())
        if digest(p) != record["sha256"]:
            raise ValueError("Baseline checkpoint damaged")
        return joblib.load(p)
    best = None
    trials = []
    for value in [0.01, 0.1, 1.0] if name == "Logit" else [2, 3, 4]:
        model = (
            LogisticRegression(C=value, max_iter=3000, random_state=42)
            if name == "Logit"
            else XGBClassifier(
                n_estimators=100,
                max_depth=value,
                learning_rate=0.1,
                reg_alpha=0.5,
                tree_method="hist",
                n_jobs=2,
                random_state=42,
            )
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(x, y)
        converged = not any(
            (issubclass(w.category, ConvergenceWarning) for w in caught)
        )
        auc = float(roc_auc_score(yv, model.predict_proba(xv)[:, 1]))
        trials.append(dict(value=value, val_auc=auc, converged=converged))
        if converged and (best is None or auc > best[0]):
            best = (auc, model)
    if best is None:
        raise ValueError("No converged baseline")
    tmp = p.with_suffix(".tmp")
    joblib.dump(best[1], tmp)
    os.replace(tmp, p)
    write_json(
        p.with_suffix(".json"),
        dict(sha256=digest(p), trials=trials, selection="US validation ROC-AUC only"),
    )
    return best[1]


def chunks_for(out, name, split, n, chunk):
    for start in range(0, n, chunk):
        yield (
            start,
            min(start + chunk, n),
            out / "chunks" / name / split / f"{start:08d}.npy",
        )


def completed(out, name, frames, cfg):
    return all(
        (
            read_chunk(p, end - start) is not None
            for split in SPLITS
            for start, end, p in chunks_for(
                out, name, split, len(frames[split]), cfg["chunk_rows"]
            )
        )
    )


def report(out, frames, cfg):
    from sklearn.metrics import average_precision_score, roc_auc_score

    metrics = []
    intervals = []
    differences = []
    for split in SPLITS:
        frame = frames[split]
        y = frame.y.to_numpy()
        probs = {}
        for name in MODEL_NAMES:
            pieces = [
                read_chunk(p, b - a)
                for a, b, p in chunks_for(
                    out, name, split, len(frame), cfg["chunk_rows"]
                )
            ]
            if any((p is None for p in pieces)):
                raise ValueError("Cannot report incomplete predictions")
            probs[name] = np.concatenate(pieces)
        export = frame[["row_id", "gvkey", "ts", "y"]].copy()
        for name, p in probs.items():
            export[name] = p
            metrics.append(
                dict(
                    split=split,
                    model=name,
                    n=len(y),
                    positive_rows=int(y.sum()),
                    roc_auc=float(roc_auc_score(y, p)),
                    pr_auc_AP=float(average_precision_score(y, p)),
                    prevalence=float(y.mean()),
                )
            )
        export.to_csv(out / (split + "_predictions.csv.gz"), index=False)
        if split == "us_val":
            continue
        groups, codes = np.unique(frame.gvkey.to_numpy(), return_inverse=True)
        rng = np.random.default_rng(cfg["seed"])
        boot = {name: [] for name in MODEL_NAMES}
        for _ in range(cfg["bootstrap_replicates"]):
            w = np.bincount(
                rng.integers(0, len(groups), len(groups)), minlength=len(groups)
            )[codes]
            if not w[y == 1].sum() or not w[y == 0].sum():
                continue
            for name, p in probs.items():
                boot[name].append(
                    [
                        roc_auc_score(y, p, sample_weight=w),
                        average_precision_score(y, p, sample_weight=w),
                    ]
                )
        for name in MODEL_NAMES:
            a = np.asarray(boot[name])
            assert len(a) >= cfg["bootstrap_replicates"] * 0.8
            for j, metric in enumerate(["roc_auc", "pr_auc_AP"]):
                lo, hi = np.quantile(a[:, j], [0.025, 0.975])
                intervals.append(
                    dict(
                        split=split,
                        model=name,
                        metric=metric,
                        ci_low=lo,
                        ci_high=hi,
                        valid_replicates=len(a),
                    )
                )
        for new in ["TabICLv2", "KumoTabular"]:
            for base in ["Logit", "XGBoost", "TEP_legacy"]:
                delta = np.asarray(boot[new]) - np.asarray(boot[base])
                for j, metric in enumerate(["roc_auc", "pr_auc_AP"]):
                    lo, hi = np.quantile(delta[:, j], [0.025, 0.975])
                    differences.append(
                        dict(
                            split=split,
                            model=new,
                            baseline=base,
                            metric=metric,
                            ci_low=lo,
                            ci_high=hi,
                            delta=float(
                                next(
                                    (
                                        r[metric]
                                        for r in metrics
                                        if r["split"] == split and r["model"] == new
                                    )
                                )
                                - next(
                                    (
                                        r[metric]
                                        for r in metrics
                                        if r["split"] == split and r["model"] == base
                                    )
                                )
                            ),
                            interpretation="Exploratory paired 95% interval, no multiplicity-adjusted significance claim",
                        )
                    )
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(intervals).to_csv(out / "cluster_bootstrap_intervals.csv", index=False)
    pd.DataFrame(differences).to_csv(out / "paired_differences.csv", index=False)
    print(pd.DataFrame(metrics).to_string(index=False), flush=True)


def run(input_dir, out, resume_zip="", cfg=None, device="cuda", weight_paths=None):
    cfg = {**DEFAULTS, **(cfg or {})}
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    started = time.monotonic()
    deadline = started + cfg["budget_hours"] * 3600 - cfg["reserve_minutes"] * 60
    if resume_zip:
        if any(out.iterdir()):
            raise ValueError(
                "Output already exists. Leave RESUME_ZIP empty to continue it."
            )
        source = Path(resume_zip)
        if source.is_dir():
            markers = list(source.rglob("fingerprint.json"))
            if len(markers) != 1:
                raise ValueError(
                    "Expected one resume fingerprint in the supplied folder"
                )
            shutil.copytree(markers[0].parent, out, dirs_exist_ok=True)
        else:
            safe_extract(source, out)
    m, frames = load_inputs(input_dir)
    features = m["features"]
    train = frames["us_train"]
    if len(train) != EXPECTED_TRAIN_ROWS or cfg["context_rows"] != EXPECTED_TRAIN_ROWS:
        raise ValueError(
            "This experiment requires all 49944 US training rows; no subsampling permitted"
        )
    ids = np.arange(len(train))
    context = train.iloc[ids]
    med, scale = preprocess_fit(context[features].to_numpy())
    arrays = {
        name: preprocess_apply(frame[features], med, scale)
        for name, frame in frames.items()
    }
    x = arrays["us_train"][ids]
    y = context.y.to_numpy(dtype=int)
    versions = {
        p: im.version(p)
        for p in [
            "numpy",
            "pandas",
            "torch",
            "tabicl",
            "structured-data-models",
            "scikit-learn",
            "xgboost",
            "scipy",
            "pyarrow",
            "huggingface-hub",
            "einops",
            "safetensors",
        ]
    }
    protocol = dict(
        config=cfg,
        input_manifest=m,
        versions=versions,
        device=device,
        code_sha256=digest(__file__),
        context_ids_sha256=hashlib.sha256(
            "\n".join(context.row_id).encode()
        ).hexdigest(),
        context_n=len(ids),
        context_positives=int(y.sum()),
        full_train=True,
        legacy_TEP=m["tep_comparison"],
        estimand="12-month ranking; US broad default / CA registered CCAA; not same event definition",
        preprocessing="Four tabular models: fit only full 49944-row US train, 28 current-quarter features plus 28 missing flags; legacy TEP keeps its original preprocessing",
        model_selection="Foundations fixed in advance; three baseline candidates each selected on US validation only",
        bootstrap="200 paired issuer-cluster replicates; exploratory intervals, conditional on fitted models",
    )
    stable = json.loads(canonical(protocol))
    stable["config"].pop("budget_hours")
    stable["config"].pop("reserve_minutes")
    fingerprint = hashlib.sha256(canonical(stable).encode()).hexdigest()
    existing = out / "fingerprint.json"
    if (
        existing.exists()
        and json.loads(existing.read_text())["fingerprint"] != fingerprint
    ):
        raise ValueError("Resume rejected: data/code/settings/versions changed")
    write_json(existing, dict(fingerprint=fingerprint))
    write_json(out / "protocol.json", protocol)
    context[["row_id", "gvkey", "ts", "horizon_end", "y"]].to_csv(
        out / "context_rows.csv.gz", index=False
    )
    write_json(
        out / "preprocessing.json",
        dict(features=features, median=med.tolist(), iqr=scale.tolist()),
    )
    write_json(out / "status.json", dict(status="RUNNING", completed_models=[]))
    package(out)

    def budget():
        if time.monotonic() >= deadline:
            raise BudgetStop()

    try:
        budget()
        import torch

        torch.set_num_threads(2)
        if device == "cuda" and (not torch.cuda.is_available()):
            raise RuntimeError("Enable GPU T4 in Kaggle settings")
        remaining_foundation = [
            name for name in FOUNDATIONS if not completed(out, name, frames, cfg)
        ]
        paths = weight_paths or (
            download_weights(out.parent / "hf_cache", cfg)
            if remaining_foundation
            else {}
        )
        if paths:
            hashes = {name: digest(path) for name, path in paths.items()}
            for key, expected in EXPECTED_WEIGHT_HASHES.items():
                if hashes.get(key) != expected:
                    raise ValueError("Unexpected pretrained weight checksum: " + key)
            old = out / "weight_hashes.json"
            if old.exists() and json.loads(old.read_text()) != hashes:
                raise ValueError("Resume weights differ")
            write_json(old, hashes)
            package(out)
        done_models = [n for n in MODEL_NAMES if completed(out, n, frames, cfg)]
        for name in MODEL_NAMES:
            budget()
            if completed(out, name, frames, cfg):
                print("REUSE", name, flush=True)
                continue
            print("FIT CONTEXT", name, len(x), "rows", flush=True)
            t = time.monotonic()
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            if name == "TEP_legacy":
                model = LegacyTEP(input_dir, frames, device)
            elif name in FOUNDATIONS:
                model = Foundation(name, paths[name], cfg, device).fit(x, y)
            else:
                model = fit_baseline(
                    name, x, y, arrays["us_val"], frames["us_val"].y.to_numpy(), out
                )
            write_json(
                out / (name + "_setup.json"),
                dict(
                    seconds=time.monotonic() - t,
                    context_rows=len(x),
                    peak_gpu_bytes=torch.cuda.max_memory_allocated()
                    if device == "cuda"
                    else None,
                ),
            )
            for split in SPLITS:
                for start, end, p in chunks_for(
                    out, name, split, len(frames[split]), cfg["chunk_rows"]
                ):
                    if read_chunk(p, end - start) is not None:
                        continue
                    budget()
                    t = time.monotonic()
                    if name == "TEP_legacy":
                        prediction = model.predict_rows(split, start, end)
                    elif name in FOUNDATIONS:
                        prediction = model.predict(arrays[split][start:end])
                    else:
                        prediction = model.predict_proba(arrays[split][start:end])[:, 1]
                    prediction = np.asarray(prediction, dtype="float64")
                    if (
                        prediction.shape != (end - start,)
                        or not np.isfinite(prediction).all()
                        or (prediction < 0).any()
                        or (prediction > 1).any()
                    ):
                        raise ValueError("Invalid model probabilities")
                    atomic_array(p, prediction)
                    done = list(done_models)
                    write_json(
                        out / "status.json",
                        dict(
                            status="RUNNING",
                            completed_models=done,
                            current_model=name,
                            split=split,
                            rows_done=end,
                            rows_total=len(frames[split]),
                            last_chunk_seconds=time.monotonic() - t,
                        ),
                    )
                    package(out)
                    print(
                        name,
                        split,
                        f"{end}/{len(frames[split])}",
                        f"{time.monotonic() - t:.1f}s",
                        flush=True,
                    )
            done_models.append(name)
            del model
            import gc

            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
        budget()
        report(out, frames, cfg)
        (out / "error.txt").unlink(missing_ok=True)
        write_json(
            out / "status.json",
            dict(
                status="COMPLETE",
                completed_models=MODEL_NAMES,
                elapsed_minutes=(time.monotonic() - started) / 60,
            ),
        )
    except BudgetStop:
        write_json(
            out / "status.json",
            dict(
                status="INCOMPLETE_BUDGET",
                completed_models=[
                    n for n in MODEL_NAMES if completed(out, n, frames, cfg)
                ],
            ),
        )
        print("Budget stop; resume using 10_full_train_resume.zip", flush=True)
    except BaseException:
        (out / "error.txt").write_text(traceback.format_exc())
        write_json(
            out / "status.json",
            dict(
                status="ERROR_OR_INTERRUPT",
                completed_models=[
                    n for n in MODEL_NAMES if completed(out, n, frames, cfg)
                ],
            ),
        )
        raise
    finally:
        print("DOWNLOAD", package(out), flush=True)
    return out
