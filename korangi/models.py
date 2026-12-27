import copy
import glob
import itertools
import json
import math
import os
import random
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message=".*max_iter was reached.*")
warnings.filterwarnings("ignore", category=FutureWarning)
H = [3, 6, 9, 12, 24, 36]
YCOLS = [f"y_{h}m" for h in H]
CHANNELS = ["fund", "mkt", "price"]
DEFAULTS = dict(
    fund_T=12,
    price_days=504,
    winsor_iqr=6.0,
    seed=42,
    batch=256,
    max_minutes_long=100,
    batch_price=64,
    lr_adam=0.001,
    lr_sgd=0.01,
    lr_multi=0.0001,
    max_epochs=100,
    patience_single=8,
    patience_multi=5,
    tep_M=72,
    tep_ff_mult=4,
    tep_dropout=0.1,
    tcn_dilations=(1, 2, 4, 8),
)
DEADLINE = {"t": None}


def set_time_budget(hours):
    DEADLINE["t"] = time.time() + hours * 3600
    log(f"Time limit: {hours} hours")


def time_left_ok(min_minutes=0):
    return DEADLINE["t"] is None or time.time() + min_minutes * 60 < DEADLINE["t"]


WINDOW_DAYS = {3: 63, 6: 126, 9: 189, 12: 252, 24: 504}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    try:
        import torch

        torch.manual_seed(s)
        torch.cuda.manual_seed_all(s)
    except ImportError:
        pass


def find_file(name, roots=("data/us/processed", "outputs/historical")):
    """Find an input or prior output by basename."""
    for r in roots:
        hits = sorted(glob.glob(os.path.join(r, "**", name), recursive=True))
        if hits:
            return hits[0]
    return None


def _data_file(data_dir, pattern):
    """Search for a data shard."""
    for root in (data_dir, os.path.dirname(os.fspath(data_dir).rstrip("/"))):
        hits = sorted(glob.glob(os.path.join(root, "**", pattern), recursive=True))
        if hits:
            return hits
    raise FileNotFoundError(f"Missing {pattern} in {data_dir}")


def _robust_fit(x2d):
    """Estimate per-feature median and interquartile range."""
    med = np.nanmedian(x2d, axis=0)
    q1, q3 = (np.nanpercentile(x2d, 25, axis=0), np.nanpercentile(x2d, 75, axis=0))
    iqr = q3 - q1
    iqr = np.where(~np.isfinite(iqr) | (iqr <= 0), np.nanstd(x2d, axis=0), iqr)
    iqr = np.where(~np.isfinite(iqr) | (iqr <= 0), 1.0, iqr)
    med = np.where(np.isfinite(med), med, 0.0)
    return (med.astype(np.float32), iqr.astype(np.float32))


def _robust_apply(x, med, iqr, w):
    """Scale and clip, returning values and missingness separately."""
    miss = ~np.isfinite(x)
    z = (x - med) / iqr
    z = np.clip(z, -w, w)
    z[miss] = 0.0
    return (z.astype(np.float32), miss)


def firm_folds(meta, k=10, seed=42, copy_indices=True):
    """Stratify firms by observed default status."""
    f = meta.groupby("gvkey").y_36m.max()
    rng = np.random.default_rng(seed)
    fold = {}
    for _, grp in f.groupby(f):
        ids = grp.index.to_numpy().copy() if copy_indices else grp.index.to_numpy()
        rng.shuffle(ids)
        for i, g in enumerate(ids):
            fold[g] = i % k
    return meta.gvkey.map(fold).astype(int).to_numpy()


def build_tensors(data_dir, out_dir, cfg=None):
    cfg = {**DEFAULTS, **(cfg or {})}
    os.makedirs(out_dir, exist_ok=True)
    feats = json.load(open(os.path.join(data_dir, "features.json")))
    FF, FM = (feats["fundamental"], feats["market_firm"] + feats["market_macro"])
    T, D = (cfg["fund_T"], cfg["price_days"])
    log("Reading panel.csv.gz")
    idc = [
        "gvkey",
        "permno",
        "datadate",
        "ts",
        "split",
        "sic",
        "price_src",
        "in_sample",
        "months_to_default",
    ]
    fpan = _data_file(data_dir, "panel.csv*")[0]
    hdr = pd.read_csv(fpan, nrows=0).columns
    use = [c for c in idc + YCOLS + FF + FM if c in hdr]
    dt = {c: np.float32 for c in FF + FM}
    dt.update({"gvkey": str, "sic": str, "price_src": str})
    pan = pd.read_csv(fpan, usecols=use, dtype=dt, parse_dates=["datadate", "ts"])
    pan = pan.sort_values(["gvkey", "datadate"]).reset_index(drop=True)
    smp = pd.read_csv(
        _data_file(data_dir, "paper_sample.csv*")[0],
        dtype={"gvkey": str},
        parse_dates=["datadate"],
    )
    pos = pan.reset_index()[["index", "gvkey", "datadate"]].merge(
        smp, on=["gvkey", "datadate"], how="inner"
    )
    obs = pos["index"].to_numpy()
    log(f"Sample rows: {len(obs)} (of {len(smp)} selected rows)")
    meta = pan.loc[
        obs,
        [
            "gvkey",
            "permno",
            "datadate",
            "ts",
            "split",
            "sic",
            "price_src",
            "months_to_default",
        ]
        + YCOLS,
    ].reset_index(drop=True)
    meta["paper_role"] = pos["paper_role"].to_numpy()
    meta["year"] = meta.ts.dt.year
    meta["fold"] = firm_folds(meta, 10, cfg["seed"])
    y = meta[YCOLS].to_numpy(np.int8)
    gstart = pan.groupby("gvkey").cumcount().to_numpy()
    widx = obs[:, None] - np.arange(T - 1, -1, -1)[None, :]
    valid = gstart[obs][:, None] - np.arange(T - 1, -1, -1)[None, :] >= 0
    widx = np.where(valid, widx, 0)
    tr = meta.split.to_numpy() == "train"
    out = {}
    scal = {}
    for name, cols in (("fund", FF), ("mkt", FM)):
        A = pan[cols].to_numpy(np.float32)
        rows_tr = np.unique(widx[tr][valid[tr]])
        med, iqr = _robust_fit(A[rows_tr])
        Z, miss = _robust_apply(A, med, iqr, cfg["winsor_iqr"])
        X = Z[widx]
        M = miss[widx]
        X[~valid] = 0.0
        M[~valid] = True
        keep = M[tr].reshape(-1, M.shape[-1]).any(0)
        X = np.concatenate([X, M[:, :, keep].astype(np.float32)], axis=2)
        out[name] = X
        scal[name] = dict(
            cols=cols,
            med=med.tolist(),
            iqr=iqr.tolist(),
            miss_flags=[c for c, k in zip(cols, keep) if k],
        )
        log(f"{name}: {X.shape}, missing indicators {int(keep.sum())}")
    del pan
    out["price"] = _price_windows(data_dir, meta, D, tr, cfg, scal)
    for k, v in out.items():
        np.save(os.path.join(out_dir, f"{k}.npy"), v)
    np.save(os.path.join(out_dir, "y.npy"), y)
    meta.to_csv(os.path.join(out_dir, "meta.csv.gz"), index=False)
    json.dump(
        {
            "scalers": scal,
            "cfg": {k: list(v) if isinstance(v, tuple) else v for k, v in cfg.items()},
            "features": {"fund": FF, "mkt": FM},
        },
        open(os.path.join(out_dir, "build_info.json"), "w"),
    )
    log("Ready", {k: v.shape for k, v in out.items()}, "y", y.shape)
    return out_dir


def _price_windows(data_dir, meta, D, tr, cfg, scal, chunk=20000):
    files = sorted(
        {os.path.basename(f): f for f in _data_file(data_dir, "prices_*.csv*")}.values()
    )
    N = len(meta)
    P = np.full((N, D, 3), np.nan, np.float32)
    perm = (
        pd.to_numeric(meta.permno, errors="coerce")
        .fillna(-1)
        .astype(np.int64)
        .to_numpy()
    )
    asof = (
        (meta.ts - pd.Timedelta(days=1)).values.astype("datetime64[D]").astype(np.int64)
    )
    for f in files:
        log("Prices:", os.path.basename(f))
        pr = pd.read_csv(
            f,
            usecols=["permno", "date", "close_idx", "high_idx", "low_idx"],
            dtype={
                "permno": np.int64,
                "close_idx": np.float32,
                "high_idx": np.float32,
                "low_idx": np.float32,
            },
            parse_dates=["date"],
        )
        pr = pr.sort_values(["permno", "date"])
        day = pr.date.values.astype("datetime64[D]").astype(np.int64)
        key = pr.permno.to_numpy() * 100000 + day
        vals = pr[["close_idx", "high_idx", "low_idx"]].to_numpy(np.float32)
        pk = pr.permno.to_numpy()
        sel = np.where(np.isin(perm, np.unique(pk)))[0]
        for s in range(0, len(sel), chunk):
            ii = sel[s : s + chunk]
            q = perm[ii] * 100000 + asof[ii]
            end = np.searchsorted(key, q, side="right") - 1
            ok = (
                (end >= 0)
                & (pk[np.maximum(end, 0)] == perm[ii])
                & (asof[ii] - day[np.maximum(end, 0)] <= 31)
            )
            ii, end = (ii[ok], end[ok])
            w = end[:, None] - np.arange(D - 1, -1, -1)[None, :]
            v = (w >= 0) & (pk[np.maximum(w, 0)] == perm[ii][:, None])
            w = np.maximum(w, 0)
            win = vals[w]
            last_close = vals[end, 0][:, None, None]
            with np.errstate(divide="ignore", invalid="ignore"):
                win = np.log(win / last_close)
            win[~v] = np.nan
            P[ii] = win
        del pr, key, vals, pk, day
    have = np.isfinite(P[:, -1, 0])
    log(f"Price histories for {have.mean():.1%} rows")
    flat = P[tr].reshape(-1, 3)
    flat = flat[np.isfinite(flat).all(1)]
    if len(flat) > 5000000:
        flat = flat[np.random.default_rng(0).choice(len(flat), 5000000, replace=False)]
    med, iqr = (
        _robust_fit(flat)
        if len(flat)
        else (np.zeros(3, np.float32), np.ones(3, np.float32))
    )
    Z = np.zeros((N, D, 4), np.float16)
    for s in range(0, N, chunk):
        p = P[s : s + chunk]
        miss = ~np.isfinite(p).all(2)
        p = np.clip((p - med) / iqr, -cfg["winsor_iqr"], cfg["winsor_iqr"])
        p[miss] = 0.0
        Z[s : s + chunk, :, :3] = p
        Z[s : s + chunk, :, 3] = miss
    del P
    scal["price"] = dict(
        cols=["log_close_rel", "log_high_rel", "log_low_rel"],
        med=med.tolist(),
        iqr=iqr.tolist(),
        miss_flags=["no_trade"],
    )
    return Z


class Data:
    """Channel tensors and split indices."""

    def __init__(self, tdir):
        self.dir = tdir
        self.X = {
            c: np.load(os.path.join(tdir, f"{c}.npy"), mmap_mode="r") for c in CHANNELS
        }
        self.y = np.load(os.path.join(tdir, "y.npy")).astype(np.float32)
        self.meta = pd.read_csv(
            os.path.join(tdir, "meta.csv.gz"),
            dtype={"gvkey": str, "sic": str},
            parse_dates=["datadate", "ts"],
        )
        self.info = json.load(open(os.path.join(tdir, "build_info.json")))
        if os.environ.get("KR_SMOKE"):
            keep = self.meta.gvkey.isin(
                pd.Series(self.meta.gvkey.unique()).sample(frac=0.15, random_state=0)
            ).to_numpy()
            self.X = {c: np.asarray(v)[keep] for c, v in self.X.items()}
            self.y = self.y[keep]
            self.meta = self.meta[keep].reset_index(drop=True)
            DEFAULTS.update(max_epochs=1, batch_price=16)
            if os.environ.get("KR_SMOKE_SHORT"):
                for k in WINDOW_DAYS:
                    WINDOW_DAYS[k] = min(WINDOW_DAYS[k], 63)
            for g in GRIDS.values():
                for k in g:
                    g[k] = g[k][:2]
            XGB_GRID.update(
                learning_rate=[0.1], max_depth=[2], n_estimators=[50], reg_alpha=[0.5]
            )
        log(
            "Data:",
            {c: self.X[c].shape for c in CHANNELS},
            "y",
            self.y.shape,
            "of",
            tdir,
        )

    def get(self, channel, idx, price_window_m=24):
        """Select a single channel or concatenate quarterly features."""
        if channel == "all_q":
            return np.concatenate([self.X["fund"][idx], self.X["mkt"][idx]], axis=2)
        if channel == "price":
            d = WINDOW_DAYS[price_window_m]
            return np.asarray(self.X["price"][idx, -d:, :])
        return np.asarray(self.X[channel][idx])

    def split_paper(self):
        """Use stored firm assignments."""
        s = self.meta.split.to_numpy()
        return {k: np.where(s == k)[0] for k in ("train", "val", "test")}

    def split_fold(self, k, n=10):
        """Rotate test and validation folds by firm."""
        f = self.meta.fold.to_numpy()
        return {
            "train": np.where((f != k) & (f != (k + 1) % n))[0],
            "val": np.where(f == (k + 1) % n)[0],
            "test": np.where(f == k)[0],
        }

    def split_time(
        self,
        train_end="2004-12-31",
        val_end="2007-12-31",
        test_start="2011-01-01",
        test_end="2020-12-31",
    ):
        """Original temporal cutoffs."""
        ts = self.meta.ts
        return {
            "train": np.where(ts <= train_end)[0],
            "val": np.where((ts > train_end) & (ts <= val_end))[0],
            "test": np.where((ts >= test_start) & (ts <= test_end))[0],
        }


def load_data(work="outputs/historical/tensors", data_dir=None, cfg=None):
    """Reuse cached tensors or build from local inputs."""
    f = find_file("build_info.json")
    if f is None and os.path.exists(os.path.join(work, "build_info.json")):
        f = os.path.join(work, "build_info.json")
    if f is None:
        data_dir = data_dir or os.path.dirname(find_file("features.json"))
        build_tensors(data_dir, work, cfg)
        f = os.path.join(work, "build_info.json")
    return Data(os.path.dirname(f))


def auc_report(y, p):
    from sklearn.metrics import roc_auc_score

    r = {}
    for j, h in enumerate(H):
        yy = y[:, j]
        r[f"auc_{h}m"] = (
            float(roc_auc_score(yy, p[:, j]))
            if 0 < yy.sum() < len(yy)
            else float("nan")
        )
    r["auc_avg"] = float(np.nanmean([r[f"auc_{h}m"] for h in H]))
    return r


def bce_sum(y, p, eps=1e-07):
    p = np.clip(p, eps, 1 - eps)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).sum(1).mean())


class Results:
    """Append one result per line."""

    def __init__(self, path="outputs/historical/results/results.jsonl"):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)

    def add(self, **row):
        row["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(self.path, "a") as fh:
            fh.write(json.dumps(row, default=float) + "\n")
        short = {
            k: round(v, 4) if isinstance(v, float) else v
            for k, v in row.items()
            if k
            in (
                "exp",
                "split",
                "channel",
                "model",
                "params",
                "val_auc_avg",
                "test_auc_avg",
            )
        }
        log("RESULT", short)

    def load(self):
        return (
            pd.read_json(self.path, lines=True)
            if os.path.exists(self.path)
            else pd.DataFrame()
        )


def load_all_results(roots=("data/us/processed", "outputs/historical")):
    rows = []
    for r in roots:
        for f in glob.glob(os.path.join(r, "**", "results.jsonl"), recursive=True):
            d = pd.read_json(f, lines=True)
            d["source"] = f
            rows.append(d)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def flat(X):
    return X.reshape(len(X), -1).astype(np.float32)


def fit_logit(Xtr, ytr, Xevals, max_iter=200, C=1.0):
    from sklearn.linear_model import LogisticRegression

    P = [np.zeros((len(X), len(H)), np.float32) for X in Xevals]
    for j in range(len(H)):
        m = LogisticRegression(
            solver="saga", penalty="l2", C=C, max_iter=max_iter, tol=0.001
        )
        m.fit(Xtr, ytr[:, j])
        for k, X in enumerate(Xevals):
            P[k][:, j] = m.predict_proba(X)[:, 1]
    return P


XGB_GRID = dict(
    learning_rate=[0.001, 0.01, 0.1],
    max_depth=[2, 3, 4],
    n_estimators=[50, 100, 250, 500],
    reg_alpha=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
)


def tune_xgb(Xtr, ytr, Xva, yva, Xte, alphas=None, gpu=None):
    import xgboost as xgb
    from sklearn.metrics import roc_auc_score

    if gpu is None:
        try:
            import torch

            gpu = torch.cuda.is_available()
        except ImportError:
            gpu = False
    alphas = alphas or XGB_GRID["reg_alpha"]
    if os.environ.get("KR_SMOKE"):
        alphas = alphas[:1]
    Pva, Pte, best = (
        np.zeros((len(Xva), 6), np.float32),
        np.zeros((len(Xte), 6), np.float32),
        [],
    )
    dtr, dva, dte = (xgb.DMatrix(Xtr), xgb.DMatrix(Xva), xgb.DMatrix(Xte))
    for j, h in enumerate(H):
        dtr.set_label(ytr[:, j])
        bj = (-1, None)
        for lr, md, a in itertools.product(
            XGB_GRID["learning_rate"], XGB_GRID["max_depth"], alphas
        ):
            if bj[1] is not None and (not time_left_ok()):
                log(f"XGB {h}m: truncated grid at deadline")
                break
            prm = dict(
                objective="binary:logistic",
                eta=lr,
                max_depth=md,
                alpha=a,
                tree_method="hist",
                device="cuda" if gpu else "cpu",
                eval_metric="logloss",
                verbosity=0,
                seed=42,
            )
            try:
                bst = xgb.train(prm, dtr, num_boost_round=max(XGB_GRID["n_estimators"]))
            except xgb.core.XGBoostError:
                prm.pop("device")
                prm["tree_method"] = "gpu_hist" if gpu else "hist"
                bst = xgb.train(prm, dtr, num_boost_round=max(XGB_GRID["n_estimators"]))
            for n in XGB_GRID["n_estimators"]:
                pv = bst.predict(dva, iteration_range=(0, n))
                s = (
                    roc_auc_score(yva[:, j], pv)
                    if 0 < yva[:, j].sum() < len(yva)
                    else 0.5
                )
                if s > bj[0]:
                    bj = (
                        s,
                        dict(
                            learning_rate=lr, max_depth=md, reg_alpha=a, n_estimators=n
                        ),
                        bst,
                        n,
                    )
        s, prm_best, bst, n = bj
        Pva[:, j] = bst.predict(dva, iteration_range=(0, n))
        Pte[:, j] = bst.predict(dte, iteration_range=(0, n))
        best.append({"horizon": h, **prm_best})
        log(f"XGB {h}m: val AUC {s:.4f} {prm_best}")
    return (Pva, Pte, best)


import torch
import torch.nn as nn
import torch.nn.functional as Fnn

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class NNModel(nn.Module):
    """Two hidden layers on a flattened history."""

    seq_out = False

    def __init__(self, T, F, h1=100, h2=20, **_):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(T * F, h1),
            nn.ReLU(),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Linear(h2, 6),
        )

    def forward(self, x):
        return self.net(x)


class LSTMModel(nn.Module):
    """Project the last recurrent state to six outputs."""

    seq_out = True

    def __init__(self, T, F, units=64, dropout=0.2, **_):
        super().__init__()
        self.lstm = nn.LSTM(F, units, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(units, 6)
        self.hid = units

    def encode(self, x):
        return self.drop(self.lstm(x)[0])

    def forward(self, x):
        return self.head(self.encode(x)[:, -1])


class _TBlock(nn.Module):
    def __init__(self, cin, cout, k, d, act, dropout):
        super().__init__()
        wn = nn.utils.parametrizations.weight_norm
        self.pad = (k - 1) * d
        self.c1 = wn(nn.Conv1d(cin, cout, k, dilation=d))
        self.c2 = wn(nn.Conv1d(cout, cout, k, dilation=d))
        self.act = nn.Tanh() if act == "tanh" else nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.down = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        h = self.drop(self.act(self.c1(Fnn.pad(x, (self.pad, 0)))))
        h = self.drop(self.act(self.c2(Fnn.pad(h, (self.pad, 0)))))
        return self.act(h + self.down(x))


class TCNModel(nn.Module):
    """Residual dilated temporal convolutions."""

    seq_out = True

    def __init__(
        self, T, F, filters=64, kernel=3, act="relu", dropout=0.1, dilations=None, **_
    ):
        super().__init__()
        dil = dilations or DEFAULTS["tcn_dilations"]
        self.blocks = nn.Sequential(
            *[
                _TBlock(F if i == 0 else filters, filters, kernel, d, act, dropout)
                for i, d in enumerate(dil)
            ]
        )
        self.head = nn.Linear(filters, 6)
        self.hid = filters

    def encode(self, x):
        return self.blocks(x.transpose(1, 2)).transpose(1, 2)

    def forward(self, x):
        return self.head(self.encode(x)[:, -1])


def sinusoid(T, M):
    pos = torch.arange(T).float()[:, None]
    i = torch.arange(0, M, 2).float()
    pe = torch.zeros(T, M)
    ang = pos / 10000 ** (i / M)
    pe[:, 0::2] = torch.sin(ang)
    pe[:, 1::2] = torch.cos(ang[:, : M // 2])
    return pe


class TEPModel(nn.Module):
    seq_out = True

    def __init__(
        self, T, F, layers=2, M=None, ff_mult=None, dropout=None, heads=None, **_
    ):
        super().__init__()
        M = M or DEFAULTS["tep_M"]
        ff = (ff_mult or DEFAULTS["tep_ff_mult"]) * M
        dropout = DEFAULTS["tep_dropout"] if dropout is None else dropout
        heads = heads or max(1, M // layers)
        self.inp = nn.Conv1d(F, M, kernel_size=1)
        self.register_buffer("pe", sinusoid(T, M))
        layer = nn.TransformerEncoderLayer(M, heads, ff, dropout, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Linear(M, 6)
        self.hid = M

    def encode(self, x):
        z = self.inp(x.transpose(1, 2)).transpose(1, 2) + self.pe[: x.shape[1]]
        return self.enc(z)

    def forward(self, x):
        return self.head(self.encode(x).max(1).values)


MODELS = {"NN": NNModel, "LSTM": LSTMModel, "TCN": TCNModel, "TEP": TEPModel}
GRIDS = {
    "NN": {"h1": [50, 100, 150, 200], "h2": [10, 20, 30, 40, 50]},
    "LSTM": {
        "units": [16, 32, 64, 96, 128, 150],
        "dropout": [0.1, 0.2, 0.3],
        "opt": ["adam", "sgd"],
    },
    "TCN": {
        "filters": [16, 32, 64, 128],
        "kernel": [1, 3, 6],
        "act": ["tanh", "relu"],
        "dropout": [0.1, 0.2, 0.3],
    },
    "TEP": {"layers": [1, 2, 3, 4, 6, 12]},
}


class Multimodal(nn.Module):
    def __init__(self, branches: dict):
        super().__init__()
        self.names = list(branches)
        self.branches = nn.ModuleDict(branches)
        dims = {n: b.hid for n, b in branches.items()}
        self.D = max(dims.values())
        self.proj = nn.ModuleDict(
            {n: nn.Linear(d, self.D) for n, d in dims.items() if d != self.D}
        )
        self.head = nn.Linear(self.D, 6)

    def forward(self, xs):
        seqs = []
        for n in self.names:
            z = self.branches[n].encode(xs[n])
            seqs.append(self.proj[n](z) if n in self.proj else z)
        return self.head(torch.cat(seqs, 1).max(1).values)


def _batches(n, bs, shuffle, rng):
    idx = rng.permutation(n) if shuffle else np.arange(n)
    for s in range(0, n, bs):
        yield idx[s : s + bs]


def _to_dev(X, b):
    if isinstance(X, dict):
        return {
            k: torch.from_numpy(np.asarray(v[b], dtype=np.float32)).to(
                DEV, non_blocking=True
            )
            for k, v in X.items()
        }
    return torch.from_numpy(np.asarray(X[b], dtype=np.float32)).to(
        DEV, non_blocking=True
    )


def _n(X):
    return len(next(iter(X.values()))) if isinstance(X, dict) else len(X)


def _seq_len(X):
    return max((v.shape[1] for v in X.values())) if isinstance(X, dict) else X.shape[1]


def _tep_micro(model, X, bs):
    if not any((isinstance(m, TEPModel) for m in model.modules())):
        return bs
    T = _seq_len(X)
    return max(1, min(bs, int(16 * (504 / T) ** 2)))


def _micro(b, micro):
    for s in range(0, len(b), micro):
        yield b[s : s + micro]


@torch.no_grad()
def predict(model, X, bs=None):
    model.eval()
    out = []
    if bs is None:
        T = max((v.shape[1] for v in X.values())) if isinstance(X, dict) else X.shape[1]
        bs = 1024 if T <= 64 else DEFAULTS["batch_price"]
        bs = min(bs, 2 * _tep_micro(model, X, bs))
    for b in _batches(_n(X), bs, False, None):
        with torch.autocast(DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda"):
            out.append(torch.sigmoid(model(_to_dev(X, b)).float()).cpu().numpy())
    return np.concatenate(out)


def fit(
    model,
    Xtr,
    ytr,
    Xva,
    yva,
    patience=8,
    bs=256,
    opt="adam",
    lr=None,
    max_epochs=None,
    max_minutes=None,
    verbose=True,
):
    model.to(DEV)
    params = [p for p in model.parameters() if p.requires_grad]
    lr = lr or (DEFAULTS["lr_sgd"] if opt == "sgd" else DEFAULTS["lr_adam"])
    optim = (
        torch.optim.SGD(params, lr=lr)
        if opt == "sgd"
        else torch.optim.Adam(params, lr=lr)
    )
    scaler = torch.amp.GradScaler(enabled=DEV.type == "cuda")
    rng = np.random.default_rng(DEFAULTS["seed"])
    best, best_state, wait, hist, t0 = (np.inf, None, 0, [], time.time())
    ytr_t = torch.from_numpy(ytr)
    micro = _tep_micro(model, Xtr, bs)
    long_seq = _seq_len(Xtr) > 64
    if micro < bs:
        log(f"Long sequence microbatch {micro} (effective batch {bs})")
    for ep in range(max_epochs or DEFAULTS["max_epochs"]):
        model.train()
        _keep_frozen_eval(model)
        tl, nb = (0.0, 0)
        for b in _batches(_n(Xtr), bs, True, rng):
            optim.zero_grad(set_to_none=True)
            lsum = 0.0
            for mb in _micro(b, micro):
                xb, yb = (_to_dev(Xtr, mb), ytr_t[mb].to(DEV))
                with torch.autocast(
                    DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda"
                ):
                    loss = (
                        Fnn.binary_cross_entropy_with_logits(
                            model(xb).float(), yb, reduction="none"
                        )
                        .sum(1)
                        .mean()
                    )
                scaler.scale(loss * (len(mb) / len(b))).backward()
                lsum += loss.item() * len(mb) / len(b)
            scaler.step(optim)
            scaler.update()
            tl += lsum
            nb += 1
        pv = predict(model, Xva)
        vl = bce_sum(yva, pv)
        hist.append((ep + 1, tl / max(nb, 1), vl))
        if verbose or long_seq:
            log(
                f"epoch {ep + 1}: train {tl / max(nb, 1):.4f}  val {vl:.4f}  ({(time.time() - t0) / 60:.1f} min)"
            )
        if not time_left_ok():
            log("Time limit reached, restoring best epoch")
            break
        if vl < best - 1e-05:
            best, wait, best_state = (vl, 0, copy.deepcopy(model.state_dict()))
        else:
            wait += 1
            if wait >= patience:
                break
        if max_minutes and (time.time() - t0) / 60 > max_minutes:
            log("Stopped at deadline")
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return (model, hist)


def _keep_frozen_eval(model):
    """Disable dropout for fully frozen modules."""
    for m in model.modules():
        ps = list(m.parameters())
        if ps and (not any((p.requires_grad for p in ps))):
            m.eval()


def freeze(module, on=True):
    for p in module.parameters():
        p.requires_grad = not on


def grid_configs(name, budget=None, seed=42):
    g = GRIDS[name]
    keys = list(g)
    allc = [dict(zip(keys, v)) for v in itertools.product(*[g[k] for k in keys])]
    if budget and budget < len(allc):
        rng = random.Random(seed)
        allc = rng.sample(allc, budget)
    return allc


def _split_xy(data, channel, sp, pw):
    return {k: (data.get(channel, v, pw), data.y[v]) for k, v in sp.items()}


def run_single(
    data,
    channel,
    model_name,
    sp,
    res,
    exp="single",
    split_name="paper",
    budget=None,
    price_window_m=24,
    save_dir="outputs/historical/results/weights",
    fixed_params=None,
    max_minutes=None,
):
    os.makedirs(save_dir, exist_ok=True)
    D = _split_xy(data, channel, sp, price_window_m)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = (D["train"], D["val"], D["test"])
    T, F = (Xtr.shape[1], Xtr.shape[2])
    tag = f"{split_name}_{channel}{('' if channel != 'price' else f'_w{price_window_m}')}_{model_name}"
    if model_name in ("Logit", "XGB"):
        t0 = time.time()
        if model_name == "Logit":
            pva, pte = fit_logit(flat(Xtr), ytr, [flat(Xva), flat(Xte)])
            params = {"solver": "saga", "penalty": "l2"}
        else:
            pva, pte, params = tune_xgb(flat(Xtr), ytr, flat(Xva), yva, flat(Xte))
        rv, rt = (auc_report(yva, pva), auc_report(yte, pte))
        res.add(
            exp=exp,
            split=split_name,
            channel=channel,
            window_m=price_window_m if channel == "price" else None,
            model=model_name,
            params=params,
            minutes=(time.time() - t0) / 60,
            **{"val_" + k: v for k, v in rv.items()},
            **{"test_" + k: v for k, v in rt.items()},
        )
        return rt
    configs = [fixed_params] if fixed_params else grid_configs(model_name, budget)
    if max_minutes is None and T > 64:
        max_minutes = DEFAULTS["max_minutes_long"]
    bs = DEFAULTS["batch_price"] if channel == "price" else DEFAULTS["batch"]
    best = (-1, None)
    for i, prm in enumerate(configs):
        if not time_left_ok():
            log("Skipping remaining configurations")
            break
        set_seed(DEFAULTS["seed"])
        t0 = time.time()
        log(f"[{tag}] configuration {i + 1}/{len(configs)}: {prm}")
        m = MODELS[model_name](T, F, **prm)
        m, hist = fit(
            m,
            Xtr,
            ytr,
            Xva,
            yva,
            patience=DEFAULTS["patience_single"],
            bs=bs,
            opt=prm.get("opt", "adam"),
            verbose=False,
            max_minutes=max_minutes,
        )
        rv = auc_report(yva, predict(m, Xva))
        log(
            f"   val AUC {rv['auc_avg']:.4f}, epochs {len(hist)}, {(time.time() - t0) / 60:.1f} min"
        )
        res.add(
            exp=exp + "_tuning",
            split=split_name,
            channel=channel,
            window_m=price_window_m if channel == "price" else None,
            model=model_name,
            params=prm,
            epochs=len(hist),
            minutes=(time.time() - t0) / 60,
            **{"val_" + k: v for k, v in rv.items()},
        )
        if rv["auc_avg"] > best[0]:
            best = (rv["auc_avg"], prm, copy.deepcopy(m.state_dict()), rv, len(hist))
    if best[1] is None:
        return None
    _, prm, state, rv, ep = best
    m = MODELS[model_name](T, F, **prm)
    m.load_state_dict(state)
    m.to(DEV)
    rt = auc_report(yte, predict(m, Xte))
    torch.save(
        {
            "state": state,
            "params": prm,
            "T": T,
            "F": F,
            "model": model_name,
            "channel": channel,
        },
        os.path.join(save_dir, tag + ".pt"),
    )
    res.add(
        exp=exp,
        split=split_name,
        channel=channel,
        window_m=price_window_m if channel == "price" else None,
        model=model_name,
        params=prm,
        epochs=ep,
        **{"val_" + k: v for k, v in rv.items()},
        **{"test_" + k: v for k, v in rt.items()},
    )
    return rt


def load_branch(tag, roots=("outputs/historical", "data/us/processed")):
    """Restore one branch by tag."""
    f = None
    for r in roots:
        hits = glob.glob(os.path.join(r, "**", tag + ".pt"), recursive=True)
        if hits:
            f = hits[0]
            break
    if f is None:
        return None
    ck = torch.load(f, map_location="cpu", weights_only=False)
    m = MODELS[ck["model"]](ck["T"], ck["F"], **ck["params"])
    m.load_state_dict(ck["state"])
    return (m, ck["params"])


REGIMES = {
    "together": dict(stages=[["fund", "mkt", "price"]], pretrained=False),
    "freeze_price": dict(stages=[["price"], ["fund", "mkt"]], pretrained=True),
    "freeze_mkt_price": dict(stages=[["price"], ["mkt"], ["fund"]], pretrained=True),
}


def _branches(
    data, model_name, chans, split_name, price_window_m, pretrained, params=None
):
    br = {}
    for c in chans:
        tag = f"{split_name}_{c}{('' if c != 'price' else f'_w{price_window_m}')}_{model_name}"
        got = load_branch(tag) if pretrained or params is None else None
        if got is None and (pretrained or params is None):
            raise FileNotFoundError(
                f"Missing weights {tag}.pt. Run the matching single-channel experiment first."
            )
        if pretrained:
            br[c] = got[0]
        else:
            prm = (params or {}).get(c) or got[1]
            X0 = data.get(c, np.arange(2), price_window_m)
            br[c] = MODELS[model_name](X0.shape[1], X0.shape[2], **prm)
    return br


class CachedEnc(nn.Module):
    def __init__(self, hid):
        super().__init__()
        self.hid = hid

    def encode(self, x):
        return x


@torch.no_grad()
def _pooled(branch, X):
    """Cache max-pooled representations."""
    branch.to(DEV).eval()
    out = []
    T = X.shape[1]
    bs = 1024 if T <= 64 else 2 * _tep_micro(branch, X, DEFAULTS["batch_price"])
    for b in _batches(len(X), bs, False, None):
        with torch.autocast(DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda"):
            z = branch.encode(_to_dev(X, b)).float().max(1).values
        out.append(z.cpu().numpy()[:, None, :])
    return np.concatenate(out).astype(np.float32)


def run_multimodal(
    data,
    model_name,
    regime,
    sp,
    res,
    split_name="paper",
    price_window_m=24,
    channels=("fund", "mkt", "price"),
    exp="multimodal",
    tag_split=None,
    max_minutes=None,
    reuse_singleton=False,
):
    """Train a subset of channels under a fusion regime."""
    R = REGIMES[regime]
    tag_split = tag_split or split_name
    chans = [c for c in ["fund", "mkt", "price"] if c in channels]
    stages = [[c for c in st if c in chans] for st in R["stages"]]
    stages = [s for s in stages if s]
    br = _branches(data, model_name, chans, tag_split, price_window_m, R["pretrained"])
    X = {k: {c: data.get(c, v, price_window_m) for c in chans} for k, v in sp.items()}
    Y = {k: data.y[v] for k, v in sp.items()}
    t0 = time.time()
    active = []
    model = None
    ep_total = 0
    pooled_cache = {}
    for si, st in enumerate(stages):
        active += st
        if (
            R["pretrained"]
            and si == 0
            and (len(st) == 1)
            and (len(stages) > 1 or (reuse_singleton and len(chans) == 1))
        ):
            continue
        prev_head = model.head if model is not None else None
        for c in active:
            freeze(br[c], on=R["pretrained"] and c not in st)
        frozen = [c for c in active if R["pretrained"] and c not in st]
        Dmax = max((br[c].hid for c in active))
        mods, XS = ({}, {k: {} for k in X})
        for c in active:
            if (
                DEFAULTS.get("cache_frozen", True)
                and c in frozen
                and (br[c].hid == Dmax)
            ):
                if c not in pooled_cache:
                    log(f"Branch {c} frozen, caching representation")
                    pooled_cache[c] = {k: _pooled(br[c], X[k][c]) for k in X}
                mods[c] = CachedEnc(br[c].hid)
                for k in X:
                    XS[k][c] = pooled_cache[c][k]
            else:
                mods[c] = br[c]
                for k in X:
                    XS[k][c] = X[k][c]
        model = Multimodal(mods)
        if prev_head is not None and prev_head.weight.shape == model.head.weight.shape:
            model.head.load_state_dict(prev_head.state_dict())
        log(f"[{regime}] stage {si + 1}: channels {active}, training {st}")
        raw_long = any((_seq_len(XS["train"][c]) > 64 for c in active))
        bs = DEFAULTS["batch_price"] if raw_long else DEFAULTS["batch"]
        mm = (
            max_minutes
            if max_minutes is not None
            else DEFAULTS["max_minutes_long"]
            if raw_long
            else None
        )
        model, hist = fit(
            model,
            XS["train"],
            Y["train"],
            XS["val"],
            Y["val"],
            patience=DEFAULTS["patience_multi"],
            bs=bs,
            verbose=True,
            max_minutes=mm,
            lr=DEFAULTS["lr_multi"] if R["pretrained"] else None,
        )
        ep_total += len(hist)
    if model is None:
        model = Multimodal({c: br[c] for c in active})
        model.head.load_state_dict(br[active[0]].head.state_dict())
        XS = {k: {c: X[k][c] for c in active} for k in X}
    rv = auc_report(Y["val"], predict(model, XS["val"]))
    pte = predict(model, XS["test"])
    rt = auc_report(Y["test"], pte)
    res.add(
        exp=exp,
        split=split_name,
        model=model_name,
        regime=regime,
        channels="+".join(active),
        window_m=price_window_m,
        epochs=ep_total,
        minutes=(time.time() - t0) / 60,
        **{"val_" + k: v for k, v in rv.items()},
        **{"test_" + k: v for k, v in rt.items()},
    )
    return (model, rt)


def shapley(values: dict, players):
    """Allocate coalition values by exact Shapley enumeration."""
    n = len(players)
    out = {}
    for p in players:
        s = 0.0
        others = [q for q in players if q != p]
        for k in range(n):
            for S in itertools.combinations(others, k):
                S = frozenset(S)
                w = (
                    math.factorial(len(S))
                    * math.factorial(n - len(S) - 1)
                    / math.factorial(n)
                )
                s += w * (values[S | {p}] - values[S])
        out[p] = s
    return out


def gini(auc):
    return 2 * auc - 1


class SingleAsMulti(nn.Module):
    """Adapt one branch to the fusion interface."""

    def __init__(self, model, channel):
        super().__init__()
        self.m = model
        self.names = [channel]

    def forward(self, xs):
        return self.m(xs[self.names[0]])


def shapley_from_results(df, exp="shapley_channels", split="paper"):
    """Compute contributions by horizon and across horizons."""
    d = df[(df.exp == exp) & (df.split == split)]
    if d.empty:
        return None
    players = ["fund", "mkt", "price"]
    out = {}
    for col in ["test_auc_avg"] + [f"test_auc_{h}m" for h in H]:
        v = {frozenset(): 0.0}
        for _, r in d.iterrows():
            v[frozenset(r.channels.split("+"))] = gini(r[col])
        if len(v) < 8:
            return None
        out[col.replace("test_auc_", "")] = {
            k: 100 * x for k, x in shapley(v, players).items()
        }
    t = pd.DataFrame(out)
    t["paper_avg"] = [PAPER["shapley_channels_pct"][c] for c in t.index]
    return t


@torch.no_grad()
def period_shapley(model, data, idx, price_window_m=24, recent_q=4, recent_days=252):
    X = {c: data.get(c, idx, price_window_m) for c in model.names}
    y = data.y[idx]
    nflag = {c: len(data.info["scalers"][c]["miss_flags"]) for c in model.names}
    players = [(c, p) for c in model.names for p in ("recent", "older")]

    def masked(S):
        Z = {}
        for c in model.names:
            x = X[c].copy()
            T = x.shape[1]
            r = recent_days if c == "price" else recent_q
            for per, sl in (("recent", slice(T - r, T)), ("older", slice(0, T - r))):
                if (c, per) not in S:
                    nf = x.shape[2] - nflag[c]
                    x[:, sl, :nf] = 0.0
                    x[:, sl, nf:] = 1.0
            Z[c] = x
        return Z

    vals = {}
    for k in range(len(players) + 1):
        for S in itertools.combinations(players, k):
            S = frozenset(S)
            vals[S] = (
                0.0
                if not S
                else gini(auc_report(y, predict(model, masked(S)))["auc_avg"])
            )
    return shapley(vals, players)


PAPER = {
    "table1": {
        "TEP": {"fund": 0.785, "mkt": 0.767, "price": 0.736},
        "TCN": {"fund": 0.78, "mkt": 0.767, "price": 0.731},
        "LSTM": {"fund": 0.777, "mkt": 0.77, "price": 0.657},
        "NN": {"fund": 0.756, "mkt": 0.772, "price": 0.708},
        "XGB": {"fund": 0.715, "mkt": 0.752, "price": 0.715},
        "Logit": {"fund": 0.702, "mkt": 0.741, "price": 0.535},
    },
    "table2": {
        "TEP": {3: 0.698, 6: 0.71, 9: 0.711, 12: 0.716, 24: 0.736},
        "TCN": {3: 0.702, 6: 0.715, 9: 0.726, 12: 0.701, 24: 0.731},
        "LSTM": {3: 0.588, 6: 0.654, 9: 0.626, 12: 0.57, 24: 0.657},
        "NN": {3: 0.702, 6: 0.703, 9: 0.702, 12: 0.705, 24: 0.708},
        "XGB": {3: 0.681, 6: 0.693, 9: 0.701, 12: 0.707, 24: 0.715},
    },
    "table3": {
        "TEP": 0.801,
        "TCN": 0.78,
        "LSTM": 0.8,
        "NN": 0.793,
        "XGB": 0.808,
        "Logit": 0.724,
    },
    "table4": {
        ("TCN", "together"): 0.812,
        ("TCN", "freeze_price"): 0.817,
        ("TCN", "freeze_mkt_price"): 0.821,
        ("TEP", "together"): 0.835,
        ("TEP", "freeze_price"): 0.841,
        ("TEP", "freeze_mkt_price"): 0.847,
    },
    "table5": {
        "auc_avg": 0.869,
        "auc_3m": 0.881,
        "auc_6m": 0.884,
        "auc_9m": 0.88,
        "auc_12m": 0.871,
        "auc_24m": 0.854,
        "auc_36m": 0.846,
    },
    "shapley_channels_pct": {"fund": 30.0, "mkt": 25.2, "price": 12.0},
}


def summary(df=None, split="paper"):
    """Compare saved scores to the paper."""
    df = load_all_results() if df is None else df
    if df.empty:
        print("No results yet")
        return {}
    d = df[df.split == split] if "split" in df else df
    out = {}
    s1 = d[
        (d.exp == "single")
        & d.channel.isin(["fund", "mkt", "price"])
        & ((d.channel != "price") | (d.window_m == 24))
    ]
    if len(s1):
        t = s1.groupby(["model", "channel"]).test_auc_avg.last().unstack()
        for c in t.columns:
            t[c + "_paper"] = [PAPER["table1"].get(m, {}).get(c) for m in t.index]
        out["table1"] = t.sort_index(axis=1)
    s2 = d[d.exp.isin(["single", "price_window"]) & (d.channel == "price")]
    if len(s2):
        t = s2.groupby(["model", "window_m"]).test_auc_avg.last().unstack()
        out["table2"] = t
        out["table2_paper"] = pd.DataFrame(PAPER["table2"]).T
    s3 = d[(d.exp == "single") & (d.channel == "all_q")]
    if len(s3):
        t = s3.groupby("model").test_auc_avg.last().to_frame("ours")
        t["paper"] = [PAPER["table3"].get(m) for m in t.index]
        out["table3"] = t
    s4 = d[d.exp == "multimodal"]
    if len(s4):
        t = s4.groupby(["model", "regime"]).test_auc_avg.last().to_frame("ours")
        t["paper"] = [PAPER["table4"].get(k) for k in t.index]
        out["table4"] = t
    s5 = df[df.exp == "cv_multimodal"]
    if len(s5) and split == "paper":
        cols = ["test_auc_avg"] + [f"test_auc_{h}m" for h in H]
        out["table5"] = pd.DataFrame(
            {"mean": s5[cols].mean(), "std": s5[cols].std(), "n_folds": len(s5)}
        )
    for k, v in out.items():
        print(f"\n=== {k} ===")
        print(v.round(3).to_string())
    return out
