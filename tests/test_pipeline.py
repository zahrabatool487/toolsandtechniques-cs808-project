"""Automated verification suite. Run after prepare.py and train.py:  pytest

Groups: schema / contract checks, split & leakage checks, end-to-end smoke tests.
"""
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src import config as c
from src.train import prepare_frame

REQUIRED_COLUMNS = (
    ["order_id", "order_purchase_timestamp", "is_late", "split"]
    + c.NUMERIC_FEATURES + c.CATEGORICAL_FEATURES
)

# Columns that are only known AFTER purchase, so they must never be model inputs.
FORBIDDEN_FEATURES = {
    "order_status", "order_approved_at", "order_delivered_carrier_date",
    "order_delivered_customer_date", "delivered_ts", "review_score",
    "review_comment_message", "is_late",
}


@pytest.fixture(scope="module")
def features():
    if not c.FEATURES_PATH.exists():
        pytest.fail("outputs/features.parquet is missing. Run `python src/prepare.py` first.")
    return pd.read_parquet(c.FEATURES_PATH)


@pytest.fixture(scope="module")
def bundle():
    if not c.MODEL_PATH.exists():
        pytest.fail("outputs/model_bundle.joblib is missing. Run `python src/train.py` first.")
    return joblib.load(c.MODEL_PATH)


# ---------------- Schema and contract checks ----------------

def test_01_required_columns_exist(features):
    missing = [col for col in REQUIRED_COLUMNS if col not in features.columns]
    assert not missing, f"Missing columns: {missing}"


def test_02_primary_key_unique_and_target_binary(features):
    assert features["order_id"].is_unique, "order_id must be unique (grain: one row per order)"
    assert features["order_id"].notna().all()
    assert set(features["is_late"].unique()) <= {0, 1}, "is_late must be 0 or 1"
    assert features["is_late"].notna().all()


def test_03_values_within_contract_ranges(features):
    assert (features["total_price"] > 0).all()
    assert (features["total_freight"] >= 0).all()
    assert features["est_days"].between(1, 200).all()
    ts = features["order_purchase_timestamp"]
    assert ts.min() >= pd.Timestamp("2016-09-04")
    assert ts.max() <= pd.Timestamp("2018-10-17 23:59:59")


def test_04_no_unflagged_sentinels(features):
    w = features["total_weight_g"]
    assert ((w > 0) | w.isna()).all(), "weight 0 must be NaN, not kept as a real value"
    assert not (features["main_payment_type"] == "not_defined").any()
    # missing values must stay real missing values, not silently become 0
    assert features["seller_hist_late_rate"].isna().any()


def test_05_row_reconciliation_is_consistent(features):
    assert c.RECON_PATH.exists(), "Run `python src/prepare.py` first."
    with open(c.RECON_PATH) as f:
        r = json.load(f)
    raw_rows = len(pd.read_csv(c.RAW_FILES["orders"]))
    assert r["raw_orders"] == raw_rows, "logged raw order count does not match the raw file"
    assert r["raw_orders"] >= r["status_delivered"] >= r["delivered_with_date"]
    assert r["post_join"] == r["delivered_with_date"], "joins must not add or lose orders"
    assert r["post_join"] - r["dropped_no_items"] == r["post_cleaning"]
    assert r["post_cleaning"] == r["final_rows"] == len(features)


# ---------------- Split and leakage checks ----------------

def test_06_splits_do_not_overlap_in_time(features):
    g = features.groupby("split")["order_purchase_timestamp"]
    assert set(g.groups) == {"train", "val", "test"}
    assert g.max()["train"] < g.min()["val"], "train and validation overlap"
    assert g.max()["val"] < g.min()["test"], "validation and test overlap"
    assert (features.loc[features["split"] == "train", "order_purchase_timestamp"]
            < pd.Timestamp(c.TRAIN_END)).all()
    assert (features.loc[features["split"] == "test", "order_purchase_timestamp"]
            >= pd.Timestamp(c.VAL_END)).all()


def test_07_no_forbidden_columns_used_as_features(bundle):
    used = set(c.NUMERIC_FEATURES) | set(c.CATEGORICAL_FEATURES)
    assert not (used & FORBIDDEN_FEATURES), f"leaky features in config: {used & FORBIDDEN_FEATURES}"
    saved = set(bundle["numeric_features"]) | set(bundle["categorical_features"])
    assert not (saved & FORBIDDEN_FEATURES), f"leaky features in saved model: {saved & FORBIDDEN_FEATURES}"


def test_08_seller_history_uses_only_past_orders(features):
    """Recompute seller history from raw data for sampled orders and compare."""
    o = pd.read_csv(c.RAW_FILES["orders"], parse_dates=[
        "order_purchase_timestamp", "order_delivered_customer_date",
        "order_estimated_delivery_date"])
    it = pd.read_csv(c.RAW_FILES["items"])
    d = o[(o["order_status"] == "delivered") & o["order_delivered_customer_date"].notna()].copy()
    d["is_late"] = (d["order_delivered_customer_date"].dt.normalize()
                    > d["order_estimated_delivery_date"].dt.normalize()).astype(int)
    first = it[it["order_item_id"] == 1][["order_id", "seller_id"]]
    d = d.merge(first, on="order_id", how="inner")

    stored = features.set_index("order_id")
    sample = d[d["order_id"].isin(stored.index)].sample(100, random_state=0)
    nonempty = 0
    for _, row in sample.iterrows():
        past = d[(d["seller_id"] == row["seller_id"])
                 & (d["order_delivered_customer_date"] < row["order_purchase_timestamp"])]
        got_n = stored.at[row["order_id"], "seller_hist_n"]
        got_rate = stored.at[row["order_id"], "seller_hist_late_rate"]
        assert int(got_n) == len(past), "seller history count uses non-past orders"
        if len(past):
            nonempty += 1
            assert abs(got_rate - past["is_late"].mean()) < 1e-9
        else:
            assert pd.isna(got_rate), "no past orders must give NaN, not 0"
    assert nonempty > 0, "sample had no seller with history, so the test proved nothing"


# ---------------- End-to-end smoke tests ----------------

def test_09_saved_model_scores_valid_sample(features, bundle):
    for key in ["pipeline", "threshold", "model_name", "numeric_features", "categorical_features"]:
        assert key in bundle, f"bundle is missing '{key}'"
    assert 0.0 < bundle["threshold"] < 1.0
    sample = prepare_frame(features[features["split"] == "test"].head(50))
    cols = bundle["numeric_features"] + bundle["categorical_features"]
    proba = bundle["pipeline"].predict_proba(sample[cols])
    assert proba.shape == (50, 2)
    p = proba[:, 1]
    assert not np.isnan(p).any()
    assert ((p >= 0) & (p <= 1)).all()
    labels = (p >= bundle["threshold"]).astype(int)
    assert set(np.unique(labels)) <= {0, 1}


def test_10_model_handles_missing_and_unseen_values(features, bundle):
    cols = bundle["numeric_features"] + bundle["categorical_features"]
    row = features[features["split"] == "test"].head(1).copy()
    for col in bundle["numeric_features"]:
        row[col] = np.nan                      # every numeric value missing
    for col in bundle["categorical_features"]:
        row[col] = "never_seen_category_xyz"   # category the model never saw
    row = prepare_frame(row)
    proba = bundle["pipeline"].predict_proba(row[cols])[:, 1]
    assert proba.shape == (1,)
    assert 0.0 <= proba[0] <= 1.0
    assert not np.isnan(proba[0])

    

# ---------------- Added: dtype and foreign-key checks ----------------
from pandas.api import types as ptypes  # noqa: E402

INTEGER_COLS = ["is_late", "n_items", "n_sellers", "est_days", "purchase_dow",
                "purchase_hour", "purchase_month", "seller_hist_n"]


def _all_strings(s):
    return bool(s.dropna().map(lambda v: isinstance(v, str)).all())


def test_11_dtypes_match_contract(features):
    assert ptypes.is_datetime64_any_dtype(features["order_purchase_timestamp"])
    for col in ["order_id", "split"] + c.CATEGORICAL_FEATURES:
        assert _all_strings(features[col]), f"{col} must hold strings"
    for col in INTEGER_COLS:
        assert ptypes.is_integer_dtype(features[col]), f"{col} must be integer"
        assert features[col].notna().all(), f"{col} must never be missing"
    for col in c.NUMERIC_FEATURES:
        assert ptypes.is_numeric_dtype(features[col]), f"{col} must be numeric"
    for col in ["order_id", "split", "order_purchase_timestamp", "total_price", "total_freight"]:
        assert features[col].notna().all(), f"{col} must never be missing"


def test_12_foreign_keys_exist():
    t = {k: pd.read_csv(p) for k, p in c.RAW_FILES.items()
         if k in ("orders", "items", "customers", "sellers", "products", "payments")}
    checks = [
        (t["orders"]["customer_id"], t["customers"]["customer_id"], "orders.customer_id"),
        (t["items"]["order_id"], t["orders"]["order_id"], "items.order_id"),
        (t["items"]["product_id"], t["products"]["product_id"], "items.product_id"),
        (t["items"]["seller_id"], t["sellers"]["seller_id"], "items.seller_id"),
        (t["payments"]["order_id"], t["orders"]["order_id"], "payments.order_id"),
    ]
    for child, parent, name in checks:
        orphans = int((~child.isin(parent)).sum())
        assert orphans == 0, f"{name} has {orphans} values with no parent row"

        

def test_13_column_ranges_match_contract_table(features):
    f = features
    assert (f["n_items"] >= 1).all()
    assert ((f["n_sellers"] >= 1) & (f["n_sellers"] <= f["n_items"])).all()
    vol = f["total_volume_cm3"]
    assert ((vol > 0) | vol.isna()).all()
    assert f["same_state"].dropna().isin([0, 1]).all()
    assert f["purchase_dow"].between(0, 6).all()
    assert f["purchase_hour"].between(0, 23).all()
    assert f["purchase_month"].between(1, 12).all()
    assert f["main_payment_type"].dropna().isin(
        ["credit_card", "boleto", "voucher", "debit_card"]).all()
    assert (f["max_installments"].dropna() >= 0).all()
    assert (f["seller_hist_n"] >= 0).all()
    assert f["seller_hist_late_rate"].dropna().between(0, 1).all()
    assert set(f["split"].unique()) == {"train", "val", "test"}