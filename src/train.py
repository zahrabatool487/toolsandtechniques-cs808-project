"""Leakage-safe training: outputs/features.parquet -> model bundle + experiment log.

Run from the repository root:  python src/train.py

Rules enforced here:
- chronological split (train < val < test), checked by assertion
- all preprocessing lives inside the sklearn Pipeline and is fitted on train only
- the threshold is tuned on validation only; test is evaluated once per frozen model
"""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (average_precision_score, confusion_matrix,  # noqa: E402
                             precision_recall_curve, roc_auc_score)
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402

from src import config as c  # noqa: E402


def prepare_frame(df):
    """Make dtypes consistent: numeric columns as float, categoricals as object with real NaN."""
    out = df.copy()
    for col in c.NUMERIC_FEATURES:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)
    for col in c.CATEGORICAL_FEATURES:
        s = out[col]
        out[col] = s.astype(object).where(s.notna(), np.nan)
    return out


def build_preprocessor():
    """All preprocessing; it is fitted only when the full pipeline is fitted on train data."""
    num = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    cat = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=20, sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num, c.NUMERIC_FEATURES),
        ("cat", cat, c.CATEGORICAL_FEATURES),
    ])


def make_models():
    return {
        "majority_baseline": DummyClassifier(strategy="prior"),
        "logistic_regression": LogisticRegression(max_iter=2000, random_state=c.SEED),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=200, max_leaf_nodes=31,
            l2_regularization=1.0, early_stopping=False, random_state=c.SEED),
    }


def best_f1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]
    denom = prec + rec
    f1 = np.divide(2 * prec * rec, denom, out=np.zeros_like(denom), where=denom > 0)
    i = int(np.argmax(f1))
    return float(thr[i]), float(f1[i])


def evaluate(y, p, thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "n": int(len(y)), "late_rate": round(float(np.mean(y)), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "threshold": round(float(thr), 4),
        "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    if not c.FEATURES_PATH.exists():
        raise FileNotFoundError("Run `python src/prepare.py` first.")
    df = prepare_frame(pd.read_parquet(c.FEATURES_PATH))
    parts = {s: df[df["split"] == s].reset_index(drop=True) for s in ["train", "val", "test"]}

    # Leakage guard: strictly chronological, no overlap
    t = {s: (p["order_purchase_timestamp"].min(), p["order_purchase_timestamp"].max())
         for s, p in parts.items()}
    assert t["train"][1] < t["val"][0], "train and validation overlap in time"
    assert t["val"][1] < t["test"][0], "validation and test overlap in time"
    print({s: f"{a:%Y-%m-%d} -> {b:%Y-%m-%d} ({len(parts[s]):,} rows)" for s, (a, b) in t.items()})

    feats = c.NUMERIC_FEATURES + c.CATEGORICAL_FEATURES
    X = {s: p[feats] for s, p in parts.items()}
    y = {s: p[c.TARGET].to_numpy() for s, p in parts.items()}

    trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    data_hash = sha256(c.FEATURES_PATH)
    runs, fitted, scores = [], {}, {}

    for name, model in make_models().items():
        print(f"Training {name} ...")
        pipe = Pipeline([("prep", build_preprocessor()), ("model", model)])
        pipe.fit(X["train"], y["train"])  # train only
        p_val = pipe.predict_proba(X["val"])[:, 1]
        p_test = pipe.predict_proba(X["test"])[:, 1]
        if name == "majority_baseline":
            thr, thr_f1 = 0.5, None  # constant score: no threshold to tune
        else:
            thr, thr_f1 = best_f1_threshold(y["val"], p_val)  # validation only
        val_m = evaluate(y["val"], p_val, thr)
        test_m = evaluate(y["test"], p_test, thr)  # frozen model, evaluated once
        fitted[name] = (pipe, thr)
        scores[name] = {"train": pipe.predict_proba(X["train"])[:, 1], "val": p_val, "test": p_test}
        runs.append({
            "timestamp_utc": trained_at, "model": name,
            "params": model.get_params(), "threshold_rule": "max F1 on validation" if thr_f1 else "fixed 0.5",
            "threshold": thr,
            "split_cutoffs": {"train_end": c.TRAIN_END, "val_end": c.VAL_END},
            "split_ranges": {s: [str(a), str(b)] for s, (a, b) in t.items()},
            "rows": {s: len(p) for s, p in parts.items()},
            "val_metrics": val_m, "test_metrics": test_m,
            "input_data_sha256": data_hash, "seed": c.SEED,
        })

    # Model selection uses VALIDATION PR-AUC only (test is never used to choose)
    best = max(runs, key=lambda r: r["val_metrics"]["pr_auc"])["model"]
    pipe, thr = fitted[best]
    print(f"\nSelected on validation PR-AUC: {best} (threshold {thr:.4f})")

    c.OUT_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "pipeline": pipe, "threshold": thr, "model_name": best,
        "numeric_features": c.NUMERIC_FEATURES, "categorical_features": c.CATEGORICAL_FEATURES,
        "split_cutoffs": {"train_end": c.TRAIN_END, "val_end": c.VAL_END},
        "trained_at_utc": trained_at, "input_data_sha256": data_hash,
        "val_metrics": next(r for r in runs if r["model"] == best)["val_metrics"],
        "test_metrics": next(r for r in runs if r["model"] == best)["test_metrics"],
    }
    joblib.dump(bundle, c.MODEL_PATH)
    with open(c.LOG_PATH, "w") as f:
        json.dump({"selected_model": best, "runs": runs}, f, indent=2, default=str)

    pred = df[["order_id", "split", c.TARGET]].copy()
    for name in scores:
        col = np.empty(len(df))
        for s in ["train", "val", "test"]:
            col[(df["split"] == s).to_numpy()] = scores[name][s]
        pred[f"score_{name}"] = col
    pred.to_parquet(c.PREDICTIONS_PATH, index=False)

    print("\nmodel                     split   PR-AUC  ROC-AUC  prec    recall  F1")
    for r in runs:
        for s in ["val", "test"]:
            m = r[f"{s}_metrics"]
            print(f"{r['model']:25s} {s:5s}  {m['pr_auc']:.4f}  {m['roc_auc']:.4f}  "
                  f"{m['precision']:.4f}  {m['recall']:.4f}  {m['f1']:.4f}")
    print(f"\nWrote {c.MODEL_PATH}\nWrote {c.LOG_PATH}\nWrote {c.PREDICTIONS_PATH}")


if __name__ == "__main__":
    main()