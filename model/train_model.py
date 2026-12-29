"""Train and compare variants on chronological splits with validation-only selection."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix
from config import load_config, artifact_dir, ROOT
from model.calibration import fit_calibration, apply_calibration, probability_metrics
from features.feature_engineering import (build_feature_table, TRANSACTION_FEATURES,
    STRONG_GRAPH_FEATURES, GRAPH_FEATURES, FEATURE_COLUMNS)

LABEL_COLUMN = "is_fraud"
VARIANTS = {
    "transaction_only": TRANSACTION_FEATURES,
    "graph_only": GRAPH_FEATURES,
    "strong_graph_plus_transaction": TRANSACTION_FEATURES + STRONG_GRAPH_FEATURES,
    "combined": FEATURE_COLUMNS,
}


def chronological_split(frame, cfg):
    dates = sorted(frame.snapshot.unique())
    v, t = cfg["model"]["validation_snapshots"], cfg["model"]["test_snapshots"]
    if v < 1 or t < 1 or len(dates) <= v+t:
        raise ValueError("Need disjoint chronological train, validation, test snapshots.")
    train_dates, val_dates, test_dates = dates[:-(v+t)], dates[-(v+t):-t], dates[-t:]
    parts = [frame[frame.snapshot.isin(ds)].copy() for ds in (train_dates,val_dates,test_dates)]
    ids = [set(part.account_id) for part in parts]
    if ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]:
        raise ValueError("Account overlap across chronological splits.")
    if any(p[LABEL_COLUMN].nunique() != 2 for p in parts):
        raise ValueError("Each split must contain positive and negative examples.")
    return parts


def metrics(y, probabilities, threshold, costs, patterns=None):
    y = np.asarray(y, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y,pred,labels=[0,1]).ravel()
    result = {"threshold": float(threshold), "n": int(len(y)), "positives": int(y.sum()),
        "precision": float(precision_score(y,pred,zero_division=0)),
        "recall": float(recall_score(y,pred,zero_division=0)),
        "f1": float(f1_score(y,pred,zero_division=0)),
        "average_precision": float(average_precision_score(y,p)),
        "roc_auc": float(roc_auc_score(y,p)), "false_positive_rate": float(fp/max(1,fp+tn)),
        "true_negative": int(tn), "false_positive": int(fp), "false_negative": int(fn),
        "true_positive": int(tp),
        "estimated_error_cost_inr": int(fp*costs["false_positive_cost_inr"]+fn*costs["false_negative_cost_inr"])}
    if patterns is not None:
        mask = (np.asarray(patterns) == "distributed") & (y == 1)
        result["distributed_fraud_n"] = int(mask.sum())
        result["distributed_fraud_recall"] = float(pred[mask].mean()) if mask.any() else None
    return result


def select_threshold(y, probabilities, costs):
    """Optimize only validation rows; ties prefer higher precision/threshold."""
    candidates = np.r_[0.0, np.unique(probabilities), np.nextafter(1.0, 2.0)]
    y = np.asarray(y, dtype=int)
    p = np.asarray(probabilities)
    ranked = []
    for threshold in candidates:
        pred = p >= threshold
        fp = np.sum(pred & (y == 0))
        fn = np.sum(~pred & (y == 1))
        cost = fp*costs["false_positive_cost_inr"] + fn*costs["false_negative_cost_inr"]
        ranked.append((cost, -float(threshold), float(threshold)))
    return min(ranked)[2]


def train(cfg, folder: Path):
    start = time.perf_counter()
    # Build feature inputs with *no access* to labels, then attach outcomes.
    features = build_feature_table(cfg, folder)
    feature_seconds = time.perf_counter() - start
    labels = pd.read_csv(folder / "labels.csv")
    frame = features.merge(labels, on=["account_id","snapshot"], validate="one_to_one")
    if len(frame) != len(features) or len(frame) != len(labels):
        raise ValueError("Feature/label keys are incomplete or mismatched.")
    train_rows, val_rows, test_rows = chronological_split(frame, cfg)
    costs, m = cfg["cost"], cfg["model"]
    results, trained = {}, {}
    for name, columns in VARIANTS.items():
        estimator = RandomForestClassifier(n_estimators=m["n_estimators"],
            max_depth=m["max_depth"], min_samples_leaf=m["min_samples_leaf"],
            class_weight="balanced", random_state=m["random_seed"], n_jobs=1)
        estimator.fit(train_rows[columns], train_rows[LABEL_COLUMN])
        val_prob = estimator.predict_proba(val_rows[columns])[:,1]
        threshold = select_threshold(val_rows[LABEL_COLUMN], val_prob, costs)
        # All architecture/threshold choices predetermined or made on validation data.
        results[name] = {"features": columns, "validation": metrics(val_rows[LABEL_COLUMN],
            val_prob, threshold, costs, val_rows.pattern)}
        trained[name] = (estimator, threshold)
    # Combined model is the declared investigation model, not chosen by looking at test outcomes.
    for name, columns in VARIANTS.items():
        estimator, threshold = trained[name]
        test_prob = estimator.predict_proba(test_rows[columns])[:,1]
        results[name]["test"] = metrics(test_rows[LABEL_COLUMN], test_prob, threshold, costs, test_rows.pattern)
    estimator, raw_threshold = trained["combined"]
    raw_val=estimator.predict_proba(val_rows[FEATURE_COLUMNS])[:,1]
    mapping,select,cal_validation=fit_calibration(val_rows[LABEL_COLUMN],raw_val,m["random_seed"])
    val_p=apply_calibration(raw_val[select],mapping)
    threshold=select_threshold(val_rows[LABEL_COLUMN].to_numpy()[select],val_p,costs)
    raw_test=estimator.predict_proba(test_rows[FEATURE_COLUMNS])[:,1]
    serving_test=apply_calibration(raw_test,mapping)
    calibration={"selected":mapping,"validation":cal_validation,
        "test_raw":probability_metrics(test_rows[LABEL_COLUMN],raw_test),
        "test_serving":probability_metrics(test_rows[LABEL_COLUMN],serving_test),
        "serving_threshold":threshold,
        "serving_test_metrics":metrics(test_rows[LABEL_COLUMN],serving_test,threshold,costs,test_rows.pattern)}
    snapshot = sorted(test_rows.snapshot.unique())[-1]
    serving = features[features.snapshot == snapshot].copy()
    input_digest = hashlib.sha256(b"".join((folder / f"{n}.csv").read_bytes()
        for n in ["accounts","transactions","confirmations"])).hexdigest()
    data_digest = hashlib.sha256(b"".join((folder / f"{n}.csv").read_bytes()
        for n in ["accounts","transactions","confirmations","labels"])).hexdigest()
    pipeline_digest = hashlib.sha256(b"".join((ROOT / n).read_bytes() for n in [
        "model/train_model.py", "model/calibration.py", "features/feature_engineering.py", "graph/build_graph.py",
        "graph/ring_detection.py"])).hexdigest()
    model_version = hashlib.sha256((data_digest+pipeline_digest+json.dumps(cfg,sort_keys=True)+sklearn.__version__).encode()).hexdigest()[:12]
    report = {"model_version": model_version, "model": "Random Forest",
        "data_digest_sha256": data_digest, "input_digest_sha256": input_digest, "pipeline_sha256": pipeline_digest, "synthetic": True,
        "splits": {name: {"snapshots": sorted(rows.snapshot.unique().tolist()),
            "candidates": len(rows), "positive": int(rows[LABEL_COLUMN].sum())}
            for name, rows in zip(["train","validation","test"],[train_rows,val_rows,test_rows])},
        "cost_assumptions": costs, "feature_build_seconds": round(feature_seconds,3),
        "pipeline_seconds": round(time.perf_counter()-start,3),
        "versions":{"python":platform.python_version(),"sklearn":sklearn.__version__,"pandas":pd.__version__},
        "variants":results, "calibration":calibration, "serving_snapshot":snapshot}
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump({"estimator":estimator, "columns":FEATURE_COLUMNS, "threshold":threshold,
                 "model_version":model_version, "snapshot":snapshot, "calibration":mapping}, folder / "model.joblib")
    serving.to_csv(folder / "serving_features.csv", index=False)
    (folder / "evaluation.json").write_text(json.dumps(report,indent=2,allow_nan=False), encoding="utf-8")
    test_summary = calibration["serving_test_metrics"]
    print(f"Train/validation/test: {len(train_rows)}/{len(val_rows)}/{len(test_rows)} candidates")
    print(f"Combined held-out AP={test_summary['average_precision']:.4f}, "
          f"precision={test_summary['precision']:.4f}, recall={test_summary['recall']:.4f}, "
          f"F1={test_summary['f1']:.4f}; validation-selected threshold={threshold:.4f}")
    print(f"Saved model version {model_version} and evaluation in {folder}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    cfg=load_config()
    train(cfg, artifact_dir(cfg))
