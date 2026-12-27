import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from korangi import frozen as E

P = Path("data/ca/11")
D = P / "canada_07_inputs"
ROOT = P.parents[1]


def main():
    m = json.loads((D / "manifest.json").read_text())
    meta = pd.read_csv(D / "meta.csv.gz")
    cov = pd.read_csv(D / "coverage.csv.gz")
    for name, sha in m["files"].items():
        assert E.sha(D / name) == sha, name
    assert meta.row_id.tolist() == cov.row_id.tolist()
    old = ROOT / "10/foundation_full_inputs"
    ref = pd.read_csv(old / "ca_test.csv.gz")
    assert ref.row_id.tolist() == meta.row_id.tolist() and np.array_equal(
        ref.y, meta.y_ccaa_12m
    )
    arrays = {
        c: np.load(D / (c + ".npy"), mmap_mode="r") for c in ["fund", "mkt", "price"]
    }
    oldfund = np.load(old / "ca_test_tep.npy", mmap_mode="r")
    for lo in range(0, len(meta), 512):
        assert np.array_equal(arrays["fund"][lo : lo + 512], oldfund[lo : lo + 512])
        for c, a in arrays.items():
            block = a[lo : lo + 512]
            assert np.isfinite(block).all()
            if c == "price":
                assert np.isin(block[:, :, 3], [0, 1]).all()
            else:
                assert np.isin(block[:, :, block.shape[2] // 2 :], [0, 1]).all()
    assert (
        pd.to_datetime(cov.last_trade_date).lt(pd.to_datetime(cov.ts))
        | cov.last_trade_date.isna()
    ).all()
    assert cov.observed_price_days.between(0, 504).all()
    assert (
        cov.observed_price_days.to_numpy() == (arrays["price"][:, :, 3] == 0).sum(1)
    ).all()
    sp = importlib.util.spec_from_file_location("legacy_K", D / "legacy_K.py")
    K = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(K)
    torch.set_num_threads(2)
    ids = np.unique(
        np.r_[
            np.flatnonzero(meta.y_ccaa_12m.eq(1))[:2],
            np.flatnonzero(cov.price_full_504)[:2],
            np.flatnonzero(cov.observed_price_days.eq(0))[:2],
        ]
    )
    predictions = {}
    for name in E.MODELS:
        model, channels = E.load_model(D, name, K, torch.device("cpu"))
        p = np.concatenate(
            [
                E.infer(model, channels, arrays, ids[i : i + 1], torch.device("cpu"))
                for i in range(len(ids))
            ]
        )
        assert np.isfinite(p).all()
        predictions[name] = p.tolist()
        del model
        print("CHECKED MODEL", name, flush=True)
    previous = pd.read_csv(D / "reference_10_predictions.csv.gz")
    err = float(
        np.max(
            np.abs(
                np.asarray(predictions["fund"]) - previous.TEP_legacy.to_numpy()[ids]
            )
        )
    )
    assert err < 0.003, err
    validation = P / "validation_runs"
    validation.mkdir(exist_ok=True)
    # Use fresh directories; never erase experiment outputs.
    import tempfile

    work = Path(tempfile.mkdtemp(prefix="resume_check_", dir=validation))
    E.run(D, work / "interrupted", budget_hours=0, smoke_rows=2)
    assert (
        json.loads((work / "interrupted/status.json").read_text())["status"]
        == "INCOMPLETE_BUDGET"
    )
    shutil.copy2(work / "11_canada_07_resume.zip", work / "saved_partial.zip")
    p = E.run(
        D, work / "resumed", resume_zip=str(work / "saved_partial.zip"), smoke_rows=2
    )
    p2 = E.run(D, work / "resumed", smoke_rows=2)
    for name in p:
        np.testing.assert_array_equal(p[name], p2[name])
    report = {
        "rows": len(meta),
        "positive_rows": int(meta.y_ccaa_12m.sum()),
        "row_ids_and_labels_exactly_match_10": True,
        "fund_tensor_bitwise_identical_to_10": True,
        "all_tensors_finite": True,
        "price_masks_match_coverage": True,
        "all_quote_dates_strictly_before_origin": True,
        "all_five_weights_load_strictly": True,
        "mixed_complete_missing_positive_rows_cpu_inference": len(ids),
        "fund_prediction_max_delta_from_GPU_10": err,
        "budget_interrupt_and_resume_test_passed": True,
        "saved_chunk_reuse_bitwise_identical": True,
        "full_GPU_test_performed": False,
        "coverage": json.loads((D / "coverage_summary.json").read_text()),
    }
    (P / "validation_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False)
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
