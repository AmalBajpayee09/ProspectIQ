"""Build a reproducible, small LightGBM artifact directly from the UCI dataset.

No live customer data or API keys are required. The shipped model is generated
by this script, not an LFS pointer. Run from the repository root.
"""
from __future__ import annotations

import hashlib
import io
import json
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from lightgbm import LGBMClassifier, early_stopping, log_evaluation

from src.data_processing import build_preprocessor, load_config, load_raw, split_data
from src.evaluate import compute_metrics
from src.train import tune_threshold

DATA_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"


def download_data(path: Path) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(DATA_URL, timeout=60) as response:
        data = response.read()
    with zipfile.ZipFile(io.BytesIO(data)) as outer:
        with zipfile.ZipFile(io.BytesIO(outer.read("bank-additional.zip"))) as inner:
            member = next(n for n in inner.namelist() if Path(n).name == "bank-additional-full.csv")
            path.write_bytes(inner.read(member))


def main() -> None:
    cfg = load_config()
    raw_path = Path(cfg["paths"]["raw_data"])
    download_data(raw_path)
    df = load_raw(cfg)
    xtr, xva, xte, ytr, yva, yte = split_data(df, cfg)
    prep = build_preprocessor(cfg)
    tr = prep.fit_transform(xtr)
    va, te = prep.transform(xva), prep.transform(xte)
    model = LGBMClassifier(n_estimators=300, learning_rate=0.05, max_depth=6,
                           num_leaves=31, random_state=cfg["project"]["random_seed"],
                           n_jobs=2, verbosity=-1)
    # No oversampling or class reweighting for the packaged model.
    model.fit(tr, ytr, eval_set=[(va, yva)], eval_metric="binary_logloss",
              callbacks=[early_stopping(30, verbose=False), log_evaluation(0)])
    vp = model.predict_proba(va)[:, 1]
    tp = model.predict_proba(te)[:, 1]
    threshold = tune_threshold(np.asarray(yva), vp, cfg)
    val = compute_metrics(np.asarray(yva), vp, threshold)
    test = compute_metrics(np.asarray(yte), tp, threshold)
    metadata = {
        "model_name": "LightGBM",
        "training_recipe": "src.bootstrap: unweighted LightGBM, stratified random split",
        "dataset": "UCI Bank Marketing (bank-additional-full.csv)",
        "dataset_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        "training_rows": len(tr), "validation_rows": len(va), "test_rows": len(te),
        "val_pr_auc": val["pr_auc"], "test_pr_auc": test["pr_auc"],
        "tuned_threshold": round(threshold, 8),
        "validation_metrics": val, "test_metrics": test,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "limitations": "Historical Portuguese marketing data; scores not externally calibrated.",
    }
    out = Path(cfg["paths"]["models_dir"])
    out.mkdir(exist_ok=True, parents=True)
    joblib.dump(model, out / "best_model.pkl", compress=3)
    joblib.dump(prep, out / "preprocessor.pkl", compress=3)
    (out / "feature_names.json").write_text(json.dumps(prep.get_feature_names_out().tolist(), indent=2))
    (out / "best_model_metadata.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
