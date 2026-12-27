import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

roots = (
    [Path.cwd()]
    if (Path.cwd() / "X_fund_12q.npy").exists()
    else list(Path("data/ca/cohort").rglob("X_fund_12q.npy"))
)
if len(roots) != 1:
    raise RuntimeError(
        "Expected exactly one Canadian test dataset; found " + str(len(roots))
    )
root = roots[0] if roots[0].is_dir() else roots[0].parent
out = (
    Path("outputs/historical/canada_results")
    if Path("outputs/historical").exists()
    else root / "evaluation_results"
)
out.mkdir(exist_ok=True)
for name, expected in json.loads((root / "evaluation_hashes.json").read_text()).items():
    h = hashlib.sha256()
    with (root / name).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    assert h.hexdigest() == expected, "File changed: " + name
X = np.load(root / "X_fund_12q.npy", mmap_mode="r")
y = np.load(root / "y_ccaa_12m.npy")
primary = np.load(root / "primary_mask.npy")
meta = pd.read_csv(root / "test_meta.csv.gz", dtype={"gvkey": str})
assert X.shape == (len(y), 12, 56) and len(meta) == len(y)
flat = X.reshape(len(y), -1)
p = np.load(root / "frozen_us_models/logit_parameters.npz")
score = flat @ p["coef"].reshape(-1) + p["intercept"][0]
pred = {"Logit_US_frozen": 1 / (1 + np.exp(-np.clip(score, -700, 700)))}
booster = xgb.Booster(params={"nthread": 2})
booster.load_model(root / "frozen_us_models/XGB_fund_12m/model.ubj")
assert booster.num_features() == flat.shape[1]
pred["XGB_US_frozen"] = booster.predict(xgb.DMatrix(flat))
metrics = []
for model, probabilities in pred.items():
    assert len(probabilities) == len(y) and np.isfinite(probabilities).all()
    meta[model] = probabilities
    for label, selected in [
        ("primary_2011_2020", primary),
        ("extended_2010_2022", np.ones(len(y), dtype=bool)),
    ]:
        yy = y[selected]
        pp = probabilities[selected]
        metrics.append(
            dict(
                model=model,
                period=label,
                n=int(selected.sum()),
                positives=int(yy.sum()),
                roc_auc=float(roc_auc_score(yy, pp)),
                average_precision=float(average_precision_score(yy, pp)),
                prevalence=float(yy.mean()),
            )
        )
meta.to_csv(out / "predictions.csv.gz", index=False)
pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
(out / "evaluation_protocol.json").write_text(
    json.dumps(
        {
            "training": "none",
            "selection": "none",
            "target": "CCAA within 12 calendar months",
            "interpretation": "Ranking transfer to narrower Canadian endpoint; US scores are not calibrated CCAA probabilities.",
            "primary": "2011-2020",
            "secondary": "2010-2022; includes primary, not independent replication",
        },
        indent=2,
    )
)
print(pd.DataFrame(metrics).to_string(index=False))
print("Saved:", out)
