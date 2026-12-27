import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

P = Path("data/ca/cohort")


# Recover only saved numerical logistic coefficients, so evaluation is version-independent.
class SavedLogit:
    pass


class ModelReader(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "sklearn.linear_model._logistic" and name == "LogisticRegression":
            return SavedLogit
        return super().find_class(module, name)


with (P / "frozen_us_models/Logit_fund_12m/model.pkl").open("rb") as f:
    m = ModelReader(f).load()
assert m.coef_.shape == (1, 672) and list(m.classes_) == [0, 1]
np.savez(
    P / "frozen_us_models/logit_parameters.npz",
    coef=m.coef_,
    intercept=m.intercept_,
    classes=m.classes_,
)
# Independent verification from delivered artifacts.
meta = pd.read_csv(
    P / "test_meta.csv.gz",
    dtype={"gvkey": str},
    parse_dates=[
        "ts",
        "rdq",
        "datadate",
        "event_date",
        "horizon_end",
        "censor_date",
        "uncertain_registry_date",
    ],
)
x = np.load(P / "X_fund_12q.npy", mmap_mode="r")
y = np.load(P / "y_ccaa_12m.npy")
d = np.load(P / "history_release_dates.npy")
mask = np.load(P / "primary_mask.npy")
assert x.shape == (len(meta), 12, 56) and np.isfinite(x).all()
assert np.array_equal(y, meta.y_ccaa_12m) and not meta.row_id.duplicated().any()
assert (np.isnat(d) | (d <= meta.ts.to_numpy()[:, None])).all()
assert (meta.datadate <= meta.rdq).all() and (meta.rdq <= meta.ts).all()
assert (meta.horizon_end == meta.ts + pd.DateOffset(months=12)).all()
expected = (meta.event_date > meta.ts) & (meta.event_date <= meta.horizon_end)
assert np.array_equal(y, expected.astype("int8"))
assert (meta.loc[y == 0, "horizon_end"] <= meta.loc[y == 0, "censor_date"]).all()
assert (meta.loc[y == 1, "event_date"] <= meta.loc[y == 1, "censor_date"]).all()
assert np.array_equal(mask, meta.ts.between("2011-01-01", "2020-12-31"))
ex = pd.read_csv(P / "issuer_exclusions.csv", dtype=str).fillna("")
assert not set(meta.gvkey) & set(ex.loc[ex.exclusion_reason.ne(""), "gvkey"])
# Reconstruct 200 sampled windows from released history and untouched US scaler.
h = pd.read_csv(
    P / "history_features_usd.csv.gz", dtype={"gvkey": str}, parse_dates=["ts"]
)
cols = json.loads((P / "feature_order.json").read_text())
s = json.loads((P / "frozen_us_models/scalers.json").read_text())["fund"]
for i in np.random.default_rng(1).choice(len(meta), 200, replace=False):
    a = (
        h.loc[(h.gvkey == meta.iloc[i].gvkey) & (h.ts <= meta.iloc[i].ts), cols]
        .tail(12)
        .to_numpy(dtype="float32")
    )
    raw = np.full((12, 28), np.nan, dtype="float32")
    raw[-len(a) :] = a
    missing = ~np.isfinite(raw)
    z = np.clip(
        (raw - np.array(s["median"], dtype="float32"))
        / np.array(s["iqr"], dtype="float32"),
        -6,
        6,
    )
    z[missing] = 0
    np.testing.assert_allclose(
        x[i],
        np.concatenate([z, missing.astype("float32")], axis=-1),
        rtol=1e-5,
        atol=1e-6,
    )
report = {
    "status": "passed",
    "rows_checked": len(meta),
    "windows_reconstructed": 200,
    "checks": [
        "shapes and finiteness",
        "one row per issuer/date",
        "no future releases",
        "observed publication dates",
        "12 calendar month target boundaries",
        "negative follow-up",
        "positive event observability",
        "primary period",
        "excluded issuers absent",
        "saved US scaler and feature order",
        "chronological window reconstruction",
    ],
    "not_verified": [
        "original vintage accounting values",
        "perfect recall of entity matching",
        "GPU execution; no GPU needed for CPU evaluation",
    ],
}
(P / "validation_report.json").write_text(json.dumps(report, indent=2))
print(report)

import hashlib

files = [
    "X_fund_12q.npy",
    "y_ccaa_12m.npy",
    "primary_mask.npy",
    "test_meta.csv.gz",
    "frozen_us_models/logit_parameters.npz",
    "frozen_us_models/XGB_fund_12m/model.ubj",
]
(P / "evaluation_hashes.json").write_text(
    json.dumps({f: hashlib.sha256((P / f).read_bytes()).hexdigest() for f in files})
)
