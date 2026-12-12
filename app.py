"""CS-808 Olist late-delivery dashboard (Streamlit).

Run from the repository root:  streamlit run app.py
Views: 1 Data Health & Provenance | 2 EDA & Subgroups | 3 Model & Decision Lab | 4 Live Scoring.
The app only READS saved files from outputs/. It never retrains.
"""
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src import config as c  # noqa: E402
from src.train import prepare_frame  # noqa: E402

st.set_page_config(page_title="Olist Late-Delivery Risk", layout="wide")

# Colours used across the dashboard
RED = "#E4572E"
TEAL = "#17A398"
BLUE = "#2E86AB"
AMBER = "#F18F01"
MIN_N = 30         # groups with fewer orders are hidden (rates would be unstable)


# ------------------------------------------------------------------ data loading
@st.cache_data
def load_features():
    df = pd.read_parquet(c.FEATURES_PATH)
    df["purchase_month_label"] = df["order_purchase_timestamp"].dt.to_period("M").astype(str)
    return df


@st.cache_data
def load_recon():
    with open(c.RECON_PATH) as f:
        return json.load(f)


@st.cache_data
def load_log():
    with open(c.LOG_PATH) as f:
        return json.load(f)


@st.cache_data
def load_scored():
    """Saved per-order model scores joined with the columns used for subgroup slicing."""
    p = pd.read_parquet(c.PREDICTIONS_PATH)
    f = pd.read_parquet(c.FEATURES_PATH, columns=["order_id", "customer_state", "main_category"])
    return p.merge(f, on="order_id", how="left")


@st.cache_resource
def load_bundle():
    """Saved model + threshold + metadata (written by train.py). Loaded once, never retrained here."""
    return joblib.load(c.MODEL_PATH)


@st.cache_data
def load_reference():
    """Training-data facts used to validate inputs in View 4 (ranges, known categories, weekday coding)."""
    df = load_features()
    tr = df[df["split"] == "train"]
    num_cols = ["n_items", "total_price", "total_freight", "total_weight_g",
                "total_volume_cm3", "est_days", "max_installments"]
    ranges = {k: (float(tr[k].min()), float(tr[k].max())) for k in num_cols}
    known = {k: set(tr[k].dropna().unique()) for k in c.CATEGORICAL_FEATURES}
    # How prepare.py numbered weekdays, learned from the data itself (so the form cannot disagree with it)
    dow_map = (df.groupby(df["order_purchase_timestamp"].dt.weekday)["purchase_dow"]
               .agg(lambda x: int(x.mode().iloc[0])).to_dict())
    defaults = {k: tr[k].mode().iloc[0] for k in
                ["seller_state", "customer_state", "main_category", "main_payment_type"]}
    return {"ranges": ranges, "known": known, "dow_map": dow_map, "defaults": defaults,
            "states": sorted(df["customer_state"].dropna().unique()),
            "seller_states": sorted(df["seller_state"].dropna().unique()),
            "categories": sorted(df["main_category"].dropna().unique()),
            "payment_types": sorted(df["main_payment_type"].dropna().unique())}


def contract_checks(df, recon):
    """Live Data Contract checks: returns a list of (check, passed, detail)."""
    g = df.groupby("split")["order_purchase_timestamp"]
    w = df["total_weight_g"]
    out = [
        ("order_id is unique (primary key)", bool(df["order_id"].is_unique), f"{len(df):,} rows"),
        ("is_late is only 0 or 1, never missing",
         bool(df["is_late"].isin([0, 1]).all()), f"late rate {df['is_late'].mean():.1%}"),
        ("total_price > 0", bool((df["total_price"] > 0).all()), f"min {df['total_price'].min():.2f}"),
        ("total_freight >= 0", bool((df["total_freight"] >= 0).all()), f"min {df['total_freight'].min():.2f}"),
        ("total_weight_g > 0 or NaN (no zero sentinel)",
         bool(((w > 0) | w.isna()).all()), f"{int(w.isna().sum())} missing kept as NaN"),
        ("est_days between 1 and 200",
         bool(df["est_days"].between(1, 200).all()), f"range {int(df['est_days'].min())} to {int(df['est_days'].max())}"),
        ("payment type 'not_defined' converted to NaN",
         bool(not (df["main_payment_type"] == "not_defined").any()), ""),
        ("purchase dates inside 2016-09-04 .. 2018-10-17",
         bool(df["order_purchase_timestamp"].between("2016-09-04", "2018-10-17 23:59:59").all()),
         f"{df['order_purchase_timestamp'].min():%Y-%m-%d} to {df['order_purchase_timestamp'].max():%Y-%m-%d}"),
        ("train < validation < test (no time overlap)",
         bool(g.max()["train"] < g.min()["val"] and g.max()["val"] < g.min()["test"]), ""),
        ("row reconciliation consistent (joins add/lose no orders)",
         bool(recon["post_join"] == recon["delivered_with_date"]
              and recon["post_cleaning"] == recon["final_rows"] == len(df)), ""),
        ("seller history is NaN (not 0) when seller has no earlier order",
         bool(df.loc[df["seller_hist_n"] == 0, "seller_hist_late_rate"].isna().all()), ""),
    ]
    return out


# ------------------------------------------------------------------ View 1
def view_data_health(df, recon):
    st.subheader("View 1: Data Health & Provenance Audit")

    st.markdown("#### Source and grain")
    a, b, c3, d = st.columns(4)
    a.metric("Prepared rows", f"{len(df):,}")
    b.metric("Grain", "1 delivered order")
    c3.metric("First purchase", f"{df['order_purchase_timestamp'].min():%Y-%m-%d}")
    d.metric("Last purchase", f"{df['order_purchase_timestamp'].max():%Y-%m-%d}")
    st.caption(
        "Source: Olist Brazilian E-Commerce Public Dataset (Kaggle), licence CC BY-NC-SA 4.0. "
        "One row = one delivered order (status delivered, delivery date present, at least one item). "
        "Target is_late = delivery calendar date after estimated calendar date. "
        "Reviews and geolocation are not used. See DATA_CONTRACT.md."
    )

    st.markdown("#### Row reconciliation (raw to prepared)")
    stages = [
        ("Raw orders", recon["raw_orders"]),
        ("Status = delivered", recon["status_delivered"]),
        ("With a delivery date", recon["delivered_with_date"]),
        ("After joins (items, payments, customers)", recon["post_join"]),
        ("After dropping orders with no items", recon["post_cleaning"]),
        ("Final prepared table", recon["final_rows"]),
    ]
    rows, prev = [], None
    for name, n in stages:
        rows.append({"Stage": name, "Rows": f"{n:,}",
                     "Removed at this stage": "" if prev is None else f"{prev - n:,}"})
        prev = n
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption(
        f"{recon['raw_orders'] - recon['final_rows']:,} of {recon['raw_orders']:,} raw orders "
        f"({(recon['raw_orders'] - recon['final_rows']) / recon['raw_orders']:.1%}) are excluded: "
        f"{recon['raw_orders'] - recon['status_delivered']:,} have a status other than delivered, "
        f"{recon['status_delivered'] - recon['delivered_with_date']:,} are marked delivered but have no delivery date, "
        f"and {recon['dropped_no_items']:,} have no items. None of them has a late/on-time label."
    )

    st.markdown("#### Data Contract checks (computed live on the prepared table)")
    checks = contract_checks(df, recon)
    table = pd.DataFrame(
        [{"Check": n, "Result": "PASS" if ok else "FAIL", "Detail": det} for n, ok, det in checks]
    )
    n_pass = sum(ok for _, ok, _ in checks)
    (st.success if n_pass == len(checks) else st.error)(f"{n_pass} of {len(checks)} checks pass")
    st.dataframe(table, hide_index=True)
    st.caption("These 11 live checks mirror the main Data Contract rules. The full automated suite is `pytest`, "
               "run from the terminal: it also checks dtypes, foreign keys against the raw files, "
               "seller history recomputed from the raw data, and the saved model.")

    st.markdown("#### Missingness by column")
    miss = df.drop(columns=["purchase_month_label"]).isna().sum()
    miss_df = pd.DataFrame({"Column": miss.index, "Missing": miss.values,
                            "% of rows": (miss.values / len(df) * 100).round(3)})
    miss_df = miss_df.sort_values("Missing", ascending=False)
    only = miss_df[miss_df["Missing"] > 0]
    if only.empty:
        st.info("No missing values.")
    else:
        st.bar_chart(only.set_index("Column")["% of rows"], color=BLUE)
        st.caption(f"Y-axis: % of the {len(df):,} rows with a missing value, only columns that have any. "
                   "Missing values stay NaN here and are imputed later inside the model pipeline.")
    st.dataframe(miss_df, hide_index=True)

    st.markdown("#### Missingness by purchase month")
    cols_with_missing = [x for x in only["Column"].tolist()] or ["seller_hist_late_rate"]
    col = st.selectbox("Column", cols_with_missing)
    by_month = df.groupby("purchase_month_label").agg(
        orders=("order_id", "size"), missing=(col, lambda s: int(s.isna().sum())))
    by_month["% missing"] = (by_month["missing"] / by_month["orders"] * 100).round(2)
    st.bar_chart(by_month["% missing"], color=AMBER)
    st.caption("Y-axis: % of that month's orders with the column missing. Early months have very few orders "
               "(see the orders column below), so their percentages are unstable.")
    if col == "seller_hist_late_rate":
        st.caption("This column is empty exactly when the seller has no earlier delivered order "
                   "(by design, never filled with 0). Early months are near 100% because the "
                   "marketplace data starts then, so this is not a data-quality defect.")
    st.dataframe(by_month.reset_index().rename(columns={"purchase_month_label": "Month"}), hide_index=True)


# ------------------------------------------------------------------ View 2
def rate_table(d, col, top=None):
    """Orders, late orders and late rate per group; groups under MIN_N orders are hidden."""
    g = d.groupby(col, observed=True)["is_late"].agg(orders="size", late="sum").reset_index()
    g = g.rename(columns={col: "group"})
    g["group"] = g["group"].astype(str)
    g["late_rate_pct"] = (g["late"] / g["orders"] * 100).round(2)
    shown = g[g["orders"] >= MIN_N].copy()
    hidden = len(g) - len(shown)
    if top:
        shown = shown.sort_values("orders", ascending=False).head(top)
    return shown, hidden


def chart_block(d, col, title, xtitle, overall_pct, color, top=None, note=""):
    st.markdown(f"**{title}**")
    table, hidden = rate_table(d, col, top)
    if table.empty:
        st.info(f"No group has at least {MIN_N} orders in this selection.")
        return
    st.bar_chart(table.set_index("group")["late_rate_pct"], color=color)
    st.caption(f"Y-axis: late rate (%), starting at 0. X-axis: {xtitle.lower()}. "
               f"Late rate of the whole selection: {overall_pct:.1f}%. "
               f"Groups with fewer than {MIN_N} orders are hidden ({hidden} hidden). {note}")
    with st.expander("Show the numbers (orders, late orders, late rate)"):
        st.dataframe(table.rename(columns={"group": xtitle, "orders": "Orders", "late": "Late orders",
                                           "late_rate_pct": "Late rate (%)"}), hide_index=True)


def view_eda(df):
    st.subheader("View 2: Interactive EDA & Subgroup Slicing")
    months = sorted(df["purchase_month_label"].unique())
    states = df["customer_state"].value_counts().index.tolist()
    cats = df["main_category"].value_counts().index.tolist()

    f1, f2 = st.columns(2)
    with f1:
        m_lo, m_hi = st.select_slider("Purchase months", options=months, value=(months[0], months[-1]))
        splits = st.multiselect("Split", ["train", "val", "test"], default=["train", "val", "test"])
    with f2:
        sel_states = st.multiselect("Customer state (leave empty for all)", states)
        sel_cats = st.multiselect("Product category (leave empty for all)", cats)

    d = df[(df["purchase_month_label"] >= m_lo) & (df["purchase_month_label"] <= m_hi)
           & df["split"].isin(splits)]
    if sel_states:
        d = d[d["customer_state"].isin(sel_states)]
    if sel_cats:
        d = d[d["main_category"].isin(sel_cats)]

    n, total = len(d), len(df)
    if n == 0:
        st.warning("No orders match these filters. Widen the month range or clear a filter.")
        return
    if n < MIN_N:
        st.warning(f"Only {n} orders match, so rates below are very unstable.")

    late = int(d["is_late"].sum())
    overall_pct = late / n * 100
    miss_cat = int(d["main_category"].isna().sum())

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Orders in selection", f"{n:,}")
    k1.caption(f"{n:,} of {total:,} prepared orders ({n / total:.1%})")
    k2.metric("Late orders", f"{late:,}")
    k2.caption(f"{late:,} of {n:,} orders in the selection")
    k3.metric("Late rate", f"{late / n:.1%}")
    k3.caption(f"{late:,} late / {n:,} orders")
    k4.metric("Avg estimated delivery", f"{d['est_days'].mean():.1f} days")
    k4.caption(f"mean over {n:,} orders")
    st.caption(f"{miss_cat:,} of {n:,} orders ({miss_cat / n:.1%}) have no product category "
               "and are left out of the category chart.")

    bins = [0, 10, 15, 20, 25, 30, 40, 200]
    labels = ["1-10", "11-15", "16-20", "21-25", "26-30", "31-40", "41+"]
    d = d.assign(est_bucket=pd.cut(d["est_days"], bins=bins, labels=labels).astype(str))

    left, right = st.columns(2)
    with left:
        chart_block(d, "purchase_month_label", "1. Late rate by purchase month", "Purchase month",
                    overall_pct, RED)
    with right:
        chart_block(d, "customer_state", "2. Late rate by customer state (15 largest)", "Customer state",
                    overall_pct, TEAL, top=15)
    left, right = st.columns(2)
    with left:
        chart_block(d, "main_category", "3. Late rate by product category (12 largest)", "Product category",
                    overall_pct, BLUE, top=12)
    with right:
        chart_block(d, "est_bucket", "4. Late rate by promised delivery time (days)", "Estimated days",
                    overall_pct, AMBER,
                    note="Estimated days = promised delivery date minus purchase date, known at purchase.")


# ------------------------------------------------------------------ View 3
def metrics_table(log):
    rows = []
    for r in log["runs"]:
        for split, label in (("val", "validation"), ("test", "test")):
            m = r[f"{split}_metrics"]
            name = r["model"] + (" (selected)" if r["model"] == log["selected_model"] else "")
            rows.append({
                "Model": name, "Split": label, "Orders": m["n"],
                "Late rate (%)": round(m["late_rate"] * 100, 2),
                "PR-AUC": m["pr_auc"], "ROC-AUC": m["roc_auc"],
                "Threshold": m["threshold"], "Precision": m["precision"],
                "Recall": m["recall"], "F1": m["f1"],
            })
    return pd.DataFrame(rows)


def confusion_counts(y, s, thr):
    flag = s >= thr
    pos = y == 1
    tp = int((flag & pos).sum())
    fp = int((flag & ~pos).sum())
    fn = int((~flag & pos).sum())
    tn = int((~flag & ~pos).sum())
    return tp, fp, fn, tn


def threshold_sweep(y, s, ratio, grid):
    """Precision, recall and cost per order for every threshold in grid (vectorised)."""
    pos = np.sort(s[y == 1])
    neg = np.sort(s[y == 0])
    tp = len(pos) - np.searchsorted(pos, grid, side="left")
    fp = len(neg) - np.searchsorted(neg, grid, side="left")
    fn = len(pos) - tp
    flagged = tp + fp
    precision = np.divide(tp, flagged, out=np.full(len(grid), np.nan), where=flagged > 0)
    recall = tp / max(len(pos), 1)
    cost = (fn * ratio + fp) / len(y)
    return pd.DataFrame({"Precision": precision, "Recall": recall}, index=grid), \
        pd.DataFrame({"Cost per order": cost}, index=grid)


def subgroup_audit(d, score_col, thr, col):
    flag = d[score_col] >= thr
    late = d["is_late"] == 1
    d = d.assign(flag=flag.astype(int), tp=(flag & late).astype(int),
                 fp=(flag & ~late).astype(int), fn=(~flag & late).astype(int))
    g = d.groupby(col).agg(orders=("is_late", "size"), late=("is_late", "sum"),
                           flagged=("flag", "sum"), tp=("tp", "sum"),
                           fp=("fp", "sum"), fn=("fn", "sum")).reset_index()
    g = g.rename(columns={col: "Group"})
    g["Late rate (%)"] = (g["late"] / g["orders"] * 100).round(2)
    g["Flag rate (%)"] = (g["flagged"] / g["orders"] * 100).round(2)
    g["Precision (%)"] = np.where(g["flagged"] > 0, g["tp"] / g["flagged"].replace(0, np.nan) * 100, np.nan).round(2)
    g["Recall (%)"] = np.where(g["late"] > 0, g["tp"] / g["late"].replace(0, np.nan) * 100, np.nan).round(2)
    shown = g[g["orders"] >= MIN_N].sort_values("orders", ascending=False).head(15)
    return shown, len(g) - int((g["orders"] >= MIN_N).sum())


def view_model_lab(log, scored):
    st.subheader("View 3: Model & Decision Lab")
    runs = {r["model"]: r for r in log["runs"]}
    selected = log["selected_model"]

    st.markdown("#### Baseline vs models (saved results from train.py)")
    st.dataframe(metrics_table(log), hide_index=True)
    left, right = st.columns(2)
    for col, split, label, color in ((left, "val", "validation", BLUE), (right, "test", "test", RED)):
        with col:
            st.markdown(f"**PR-AUC on {label} split**")
            st.bar_chart(pd.Series({m: runs[m][f"{split}_metrics"]["pr_auc"] for m in runs}), color=color)
            base = runs[selected][f"{split}_metrics"]["late_rate"]
            st.caption(f"Y-axis: PR-AUC, starting at 0. A model with no skill scores about the late rate "
                       f"of that split ({base:.1%}). The model was chosen on validation PR-AUC only; "
                       "the test split was evaluated once per frozen model.")

    st.markdown("#### Decision lab: threshold, precision, recall and cost")
    lab_models = [m for m in runs if m != "majority_baseline"]
    c1, c2, c3 = st.columns(3)
    split_label = c1.radio("Split to explore", ["validation", "test"], horizontal=True)
    model = c2.selectbox("Model", lab_models,
                         index=lab_models.index(selected) if selected in lab_models else 0)
    ratio = c3.number_input("Cost of one missed late order, in units of one false alarm",
                            min_value=1.0, max_value=100.0, value=5.0, step=1.0)
    st.caption("The cost ratio is an assumption, not a measured value: a missed late order is assumed to cost "
               f"{ratio:g} times as much as a false alarm. Change it to see how the best threshold moves.")

    saved_thr = round(float(runs[model]["threshold"]), 3)
    thr = st.slider("Decision threshold: flag an order when its risk score is at or above this",
                    0.0, 1.0, saved_thr, 0.001, format="%.3f", key=f"thr_{model}")
    st.caption(f"Saved threshold for {model}: {saved_thr:.3f} (chosen on the validation split only).")
    if split_label == "test":
        st.warning("You are looking at the held-out test split. Choosing a threshold because it looks best "
                   "here would be tuning on the test set, which makes the test results dishonest. "
                   "Use this view to understand behaviour, not to pick a new threshold.")

    split = "val" if split_label == "validation" else "test"
    d = scored[scored["split"] == split]
    y = d["is_late"].to_numpy()
    s = d[f"score_{model}"].to_numpy()
    n, n_late = len(y), int(y.sum())
    tp, fp, fn, tn = confusion_counts(y, s, thr)
    flagged = tp + fp
    precision = tp / flagged if flagged else float("nan")
    recall = tp / n_late if n_late else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if flagged and tp else 0.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Orders flagged", f"{flagged:,}")
    k1.caption(f"{flagged:,} of {n:,} orders ({flagged / n:.1%})")
    k2.metric("Precision", "n/a" if not flagged else f"{precision:.1%}")
    k2.caption(f"{tp:,} late of {flagged:,} flagged")
    k3.metric("Recall", f"{recall:.1%}")
    k3.caption(f"{tp:,} caught of {n_late:,} late orders")
    k4.metric("F1", f"{f1:.3f}")
    k4.caption("balance of precision and recall")

    st.markdown("**Confusion matrix** (counts of orders)")
    st.dataframe(pd.DataFrame(
        {"Flagged": [tp, fp], "Not flagged": [fn, tn]},
        index=["Actually late", "Actually on time"]))
    st.caption(f"Flagged and late = {tp:,} (caught). Flagged but on time = {fp:,} (false alarms). "
               f"Not flagged but late = {fn:,} (missed). Not flagged and on time = {tn:,}.")

    st.markdown("**Cost** (in units of one false alarm)")
    cost_model = fn * ratio + fp
    cost_none = n_late * ratio
    cost_all = n - n_late
    m1, m2, m3 = st.columns(3)
    m1.metric("This threshold", f"{cost_model:,.0f}")
    m1.caption(f"{fn:,} missed x {ratio:g} + {fp:,} false alarms; {cost_model / n:.3f} per order")
    m2.metric("Flag nothing", f"{cost_none:,.0f}")
    m2.caption(f"{n_late:,} late orders x {ratio:g}; {cost_none / n:.3f} per order")
    m3.metric("Flag everything", f"{cost_all:,.0f}")
    m3.caption(f"{cost_all:,} on-time orders as false alarms; {cost_all / n:.3f} per order")
    if cost_model >= min(cost_none, cost_all):
        st.warning("At this threshold and cost ratio the model costs at least as much as the cheaper "
                   "do-nothing option, so acting on its flags would not pay off under this assumption.")
    else:
        st.success("At this threshold and cost ratio the model costs less than both do-nothing options.")

    grid = np.round(np.arange(0.0, 1.0001, 0.01), 2)
    pr_curve, cost_curve = threshold_sweep(y, s, ratio, grid)
    cl, cr = st.columns(2)
    with cl:
        st.markdown("**Precision and recall across thresholds**")
        st.line_chart(pr_curve, color=[BLUE, RED])
        st.caption("X-axis: threshold (0 to 1). Y-axis: share (0 to 1). Raising the threshold flags fewer "
                   "orders: precision tends to rise and recall falls.")
    with cr:
        st.markdown("**Cost per order across thresholds**")
        st.line_chart(cost_curve, color=AMBER)
        st.caption(f"X-axis: threshold. Y-axis: cost per order in false-alarm units at a {ratio:g}:1 ratio. "
                   "A threshold of 1.0 flags nothing, and 0.0 flags everything.")

    st.markdown("#### Subgroup error audit (at the threshold above)")
    dim = st.selectbox("Slice by", ["Customer state", "Product category"])
    col = "customer_state" if dim == "Customer state" else "main_category"
    audit, hidden = subgroup_audit(d, f"score_{model}", thr, col)
    if audit.empty:
        st.info(f"No group has at least {MIN_N} orders.")
        return
    st.dataframe(audit.rename(columns={
        "orders": "Orders", "late": "Late orders", "flagged": "Flagged",
        "fp": "False alarms", "fn": "Missed late"})[
        ["Group", "Orders", "Late orders", "Late rate (%)", "Flagged", "Flag rate (%)",
         "Precision (%)", "Recall (%)", "False alarms", "Missed late"]], hide_index=True)
    a1, a2 = st.columns(2)
    with a1:
        st.markdown("**Share of orders flagged (%)**")
        st.bar_chart(audit.set_index("Group")["Flag rate (%)"], color=TEAL)
    with a2:
        st.markdown("**Share of late orders caught (recall, %)**")
        st.bar_chart(audit.set_index("Group")["Recall (%)"], color=RED)
    st.caption(f"The 15 largest groups with at least {MIN_N} orders in the {split_label} split "
               f"({hidden} smaller groups hidden). Y-axes start at 0. Groups with few late orders give noisy "
               "recall: check the Late orders column before reading a bar.")


# ------------------------------------------------------------------ View 4
# (column, required, rule, message). Ranges come from DATA_CONTRACT.md.
INPUT_RULES = [
    ("n_items", True, lambda v: v >= 1 and v == int(v), "must be a whole number, at least 1"),
    ("n_sellers", True, lambda v: v >= 1 and v == int(v), "must be a whole number, at least 1"),
    ("total_price", True, lambda v: v > 0, "must be greater than 0"),
    ("total_freight", True, lambda v: v >= 0, "must be 0 or more"),
    ("total_weight_g", False, lambda v: v > 0, "must be greater than 0 (a weight of 0 is treated as missing in this project)"),
    ("total_volume_cm3", False, lambda v: v > 0, "must be greater than 0"),
    ("same_state", False, lambda v: v in (0, 1), "must be 0 or 1"),
    ("est_days", True, lambda v: 1 <= v <= 200, "must be between 1 and 200"),
    ("purchase_dow", True, lambda v: v in range(7), "must be a whole number from 0 to 6"),
    ("purchase_hour", True, lambda v: v in range(24), "must be a whole number from 0 to 23"),
    ("purchase_month", True, lambda v: v in range(1, 13), "must be a whole number from 1 to 12"),
    ("max_installments", False, lambda v: v >= 0, "must be 0 or more"),
    ("seller_hist_n", True, lambda v: v >= 0 and v == int(v), "must be a whole number, 0 or more"),
    ("seller_hist_late_rate", False, lambda v: 0 <= v <= 1, "must be between 0 and 1"),
]


def validate_row(row, ref, purchase_date=None):
    """Return (errors, warnings). Errors block scoring; warnings still allow it."""
    errors, warnings, missing, bad_cols = [], [], [], set()
    for col, required, ok, msg in INPUT_RULES:
        v = row.get(col)
        if v is None or pd.isna(v):
            if required:
                errors.append(f"{col} is required.")
                bad_cols.add(col)
            else:
                missing.append(col)
            continue
        try:
            v = float(v)
        except (TypeError, ValueError):
            errors.append(f"{col} is not a number (got {v!r}).")
            bad_cols.add(col)
            continue
        if not ok(v):
            errors.append(f"{col} {msg} (got {v:g}).")
            bad_cols.add(col)

    def present(k):
        return row.get(k) is not None and not pd.isna(row.get(k))

    def usable(*keys):
        return all(present(k) and k not in bad_cols for k in keys)

    if usable("n_items", "n_sellers") and float(row["n_sellers"]) > float(row["n_items"]):
        errors.append("n_sellers cannot be larger than n_items.")
    if usable("seller_hist_n") and float(row["seller_hist_n"]) == 0 and present("seller_hist_late_rate"):
        errors.append("seller_hist_late_rate must be empty when the seller has no earlier delivered orders.")
    if usable("seller_hist_n") and float(row["seller_hist_n"]) > 0 and not present("seller_hist_late_rate"):
        missing.append("seller_hist_late_rate")

    for k in c.CATEGORICAL_FEATURES:
        if not present(k):
            missing.append(k)
        elif row[k] not in ref["known"][k]:
            warnings.append(f"{k} = {row[k]!r} was never seen in the training data. "
                            "The model treats it as an unknown category, so the score is less reliable.")
    for k, (lo, hi) in ref["ranges"].items():
        v = row.get(k)
        if k in bad_cols or v is None or pd.isna(v):
            continue
        if not (lo <= float(v) <= hi):
            warnings.append(f"{k} = {float(v):g} is outside the range seen in training ({lo:g} to {hi:g}). "
                            "The model is extrapolating, so treat the score with extra caution.")
    if missing:
        warnings.append("Missing values: " + ", ".join(sorted(set(missing))) + ". The model fills a missing number "
                        "with the training median and treats a missing category as its own 'missing' label. "
                        "For states, which were never missing in training, it simply contributes nothing. "
                        "The score is therefore less reliable.")
    if purchase_date is not None and not (date(2016, 9, 4) <= purchase_date <= date(2018, 10, 17)):
        warnings.append("The purchase date is outside 2016-09-04 to 2018-10-17, the period covered by the data the "
                        "model learned from. The model only sees the month, weekday and hour, not the year, so it "
                        "cannot tell that conditions may have changed. Treat the score with extra caution.")
    return errors, warnings


def score_frame(bundle, frame):
    """Risk scores from the SAVED pipeline. Inference only: nothing is fitted here."""
    cols = bundle["numeric_features"] + bundle["categorical_features"]
    X = prepare_frame(frame.reindex(columns=cols))
    return bundle["pipeline"].predict_proba(X[cols])[:, 1]


def scope_caveats(bundle):
    tm = bundle["test_metrics"]
    st.info(
        "**Scope and caveats (from SYSTEM_CARD.md)**\n\n"
        "- **Intended use:** help an analyst decide which orders to review for delivery risk at purchase time.\n"
        "- **Out of scope:** never use a flag to penalise, suspend, rank or deny service to a seller or customer, "
        "and do not use this in a commercial product (the data licence is non-commercial).\n"
        f"- **Weak signal:** on the held-out test period, only {tm['precision']:.1%} of flagged orders were actually "
        f"late (the late rate was {tm['late_rate']:.1%}), and {tm['recall']:.1%} of late orders were flagged.\n"
        "- **Old, one-market data:** trained on one Brazilian marketplace, 2016 to 2018. The late rate varied a lot "
        "between months, so scores do not carry over reliably to other periods or markets.\n"
        "- **The score is a risk score, not a calibrated probability.**"
    )


def csv_template(bundle, ref):
    d = ref["defaults"]
    base = {
        "n_items": 1, "n_sellers": 1, "total_price": 120.0, "total_freight": 20.0,
        "total_weight_g": 700.0, "total_volume_cm3": 7000.0,
        "same_state": int(d["seller_state"] == d["customer_state"]),
        "est_days": 24, "purchase_dow": ref["dow_map"][2], "purchase_hour": 14, "purchase_month": 6,
        "max_installments": 1, "seller_hist_n": 20, "seller_hist_late_rate": 0.07,
        "main_category": d["main_category"], "seller_state": d["seller_state"],
        "customer_state": d["customer_state"], "main_payment_type": d["main_payment_type"],
    }
    second = dict(base, total_weight_g=None, est_days=10)   # example of a missing value
    cols = bundle["numeric_features"] + bundle["categorical_features"]
    return pd.DataFrame([base, second])[cols].to_csv(index=False)


def view_csv_scoring(bundle, ref):
    cols = bundle["numeric_features"] + bundle["categorical_features"]
    names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow_text = ", ".join(f"{code} = {name}" for code, name in
                         sorted((ref["dow_map"][i], names[i]) for i in range(7)))
    st.markdown("#### Score many orders from a CSV file")
    st.caption("One row per order, with exactly these columns (any order). Leave a cell empty if a value is "
               "unknown. Every row is checked before scoring: rows with impossible values are rejected with a "
               "reason, and rows with missing or unusual values are scored with a warning.")
    st.download_button("Download a CSV template", csv_template(bundle, ref),
                       file_name="scoring_template.csv", mime="text/csv")
    with st.expander("Column guide"):
        st.markdown(
            "- `purchase_dow` uses the project's coding: " + dow_text + ".\n"
            "- `same_state` is 1 if seller and customer are in the same state, 0 if not, empty if unknown.\n"
            "- `seller_hist_n` is the number of the seller's earlier delivered orders; "
            "`seller_hist_late_rate` is their late share (0 to 1) and must be empty when `seller_hist_n` is 0.\n"
            "- Allowed ranges are in DATA_CONTRACT.md (for example total_price > 0, est_days from 1 to 200, "
            "purchase_hour 0 to 23).\n"
            "- Columns: " + ", ".join(f"`{c_}`" for c_ in cols))

    up = st.file_uploader("Upload a CSV file", type=["csv"])
    if up is None:
        return
    try:
        raw = pd.read_csv(up)
    except Exception as exc:  # unreadable file
        st.error(f"This file could not be read as a CSV ({exc}). Check that it is a comma-separated text file.")
        return
    if raw.empty:
        st.error("The file has no data rows.")
        return
    absent = [k for k in cols if k not in raw.columns]
    if absent:
        st.error("These required columns are missing: " + ", ".join(absent)
                 + ". Download the template to see the expected columns.")
        return
    extra = [k for k in raw.columns if k not in cols]
    if extra:
        st.info("Ignored columns that the model does not use: " + ", ".join(extra))
    if len(raw) > 5000:
        st.warning(f"The file has {len(raw):,} rows. Only the first 5,000 are scored.")
        raw = raw.head(5000)

    data = raw[cols].copy()
    status, issues, ok_rows = [], [], []
    for i, rec in enumerate(data.to_dict("records")):
        errs, warns = validate_row(rec, ref)
        if errs:
            status.append("Rejected")
            issues.append(" | ".join(errs))
        else:
            ok_rows.append(i)
            status.append("Scored with warnings" if warns else "Scored")
            issues.append(" | ".join(warns))

    result = pd.DataFrame({"CSV row": [i + 2 for i in range(len(data))], "Status": status,
                           "Risk score": np.nan, "Decision": "", "Issues": issues})
    thr = float(bundle["threshold"])
    if ok_rows:
        scores = score_frame(bundle, data.iloc[ok_rows])
        result.loc[ok_rows, "Risk score"] = np.round(scores, 4)
        result.loc[ok_rows, "Decision"] = np.where(scores >= thr, "FLAG", "No flag")

    n = len(result)
    n_rej = int((result["Status"] == "Rejected").sum())
    n_warn = int((result["Status"] == "Scored with warnings").sum())
    n_flag = int((result["Decision"] == "FLAG").sum())
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Rows in file", f"{n:,}")
    k2.metric("Scored", f"{n - n_rej:,}")
    k2.caption(f"{n - n_rej:,} of {n:,} rows ({(n - n_rej) / n:.1%})")
    k3.metric("Rejected", f"{n_rej:,}")
    k3.caption("impossible or non-numeric values" if n_rej else "none")
    k4.metric("Flagged", f"{n_flag:,}")
    k4.caption(f"{n_flag:,} of {n - n_rej:,} scored rows at threshold {thr:.3f}" if n > n_rej else "no rows scored")
    if n_rej:
        st.error(f"{n_rej:,} row(s) were rejected and not scored. The Issues column says why.")
    if n_warn:
        st.warning(f"{n_warn:,} row(s) were scored with warnings: missing, unseen or unusual values make "
                   "those scores less reliable.")
    if not n_rej and not n_warn:
        st.success("All rows passed validation.")

    show = st.radio("Show", ["All rows", "Only rows with problems"], horizontal=True)
    table = result if show == "All rows" else result[result["Status"] != "Scored"]
    st.dataframe(table.head(500), hide_index=True)
    if len(table) > 500:
        st.caption(f"Showing the first 500 of {len(table):,} rows. Download the file for all rows.")
    out = pd.concat([result.reset_index(drop=True), data.reset_index(drop=True)], axis=1)
    st.download_button("Download scored results (CSV)", out.to_csv(index=False),
                       file_name="scored_orders.csv", mime="text/csv")
    st.caption("Risk scores rank orders by risk; they are not probabilities. Flags are for analyst review only.")


def view_live_scoring(bundle):
    st.subheader("View 4: Live Scoring / What-If Tool")
    st.caption(f"Scores with the saved model ({bundle['model_name']}, trained {bundle['trained_at_utc']}). "
               "It only runs the saved pipeline: nothing is trained or fitted in this view.")
    ref = load_reference()
    mode = st.radio("Input method", ["Single order (form)", "Many orders (CSV upload)"], horizontal=True)
    if mode.startswith("Many"):
        view_csv_scoring(bundle, ref)
        scope_caveats(bundle)
        return

    UNK, OTHER = "(unknown)", "(other: not in training data)"

    def pick(label, options, default, extra=()):
        opts = [UNK] + list(extra) + list(options)
        return st.selectbox(label, opts, index=opts.index(default))

    st.markdown("#### Enter an order (what is known at purchase time)")
    st.caption("Values are checked below instead of being blocked, so you can try out-of-range inputs "
               "(a negative price, hour 25, weight 0) and see the explanation.")
    left, right = st.columns(2)
    with left:
        purchase_date = st.date_input("Purchase date", value=date(2018, 6, 15))
        hour = st.number_input("Purchase hour (0 to 23)", value=14, step=1)
        est_days = st.number_input("Promised delivery time in days (estimated date minus purchase date)",
                                   value=24, step=1)
        n_items = st.number_input("Number of items", value=1, step=1)
        n_sellers = st.number_input("Number of sellers", value=1, step=1)
        price = st.number_input("Total price", value=120.0, step=10.0)
        freight = st.number_input("Total freight", value=20.0, step=1.0)
        hist_n = st.number_input("Seller's earlier delivered orders (0 if none)", value=20, step=1)
        hist_rate = None
        if hist_n > 0:
            hist_rate = st.slider("Seller's earlier late rate (%)", 0, 100, 7) / 100
    with right:
        w_unknown = st.checkbox("Weight unknown")
        weight = st.number_input("Total weight (grams)", value=700.0, step=50.0, disabled=w_unknown)
        v_unknown = st.checkbox("Volume unknown")
        volume = st.number_input("Total volume (cm3)", value=7000.0, step=500.0, disabled=v_unknown)
        seller_state = pick("Seller state", ref["seller_states"], ref["defaults"]["seller_state"])
        customer_state = pick("Customer state", ref["states"], ref["defaults"]["customer_state"])
        category = pick("Product category", ref["categories"], ref["defaults"]["main_category"], extra=[OTHER])
        pay_type = pick("Payment type", ref["payment_types"], ref["defaults"]["main_payment_type"])
        i_unknown = st.checkbox("Installments unknown")
        installments = st.number_input("Installments", value=1, step=1, disabled=i_unknown)

    def val(x):
        return None if x == UNK else x

    row = {
        "n_items": n_items, "n_sellers": n_sellers, "total_price": price, "total_freight": freight,
        "total_weight_g": None if w_unknown else weight,
        "total_volume_cm3": None if v_unknown else volume,
        "same_state": None if UNK in (seller_state, customer_state) else int(seller_state == customer_state),
        "est_days": est_days,
        "purchase_dow": ref["dow_map"][purchase_date.weekday()],
        "purchase_hour": hour, "purchase_month": purchase_date.month,
        "max_installments": None if i_unknown else installments,
        "seller_hist_n": hist_n, "seller_hist_late_rate": hist_rate,
        "main_category": "other_unseen_category" if category == OTHER else val(category),
        "seller_state": val(seller_state), "customer_state": val(customer_state),
        "main_payment_type": val(pay_type),
    }

    errors, warnings = validate_row(row, ref, purchase_date)
    st.markdown("#### Result")
    for e in errors:
        st.error(e)
    if errors:
        st.info("Fix the input above to see a score.")
        scope_caveats(bundle)
        return
    for w in warnings:
        st.warning(w)

    score = float(score_frame(bundle, pd.DataFrame([row]))[0])
    thr = float(bundle["threshold"])
    r1, r2, r3 = st.columns(3)
    r1.metric("Risk score", f"{score:.3f}")
    r2.metric("Decision threshold", f"{thr:.3f}")
    r3.metric("Decision", "FLAG" if score >= thr else "No flag")
    if score >= thr:
        st.warning("FLAG: this order's risk score is at or above the threshold, so it is marked as higher risk "
                   "of late delivery. Use it only to prioritise human review.")
    else:
        st.success("No flag: this order's risk score is below the threshold.")
    st.caption(f"The threshold ({thr:.3f}) was chosen on the validation split only. The score ranks orders by "
               "risk: it is not the chance that this order will be late.")

    with st.expander("Exactly what the model received"):
        st.dataframe(pd.DataFrame({
            "Feature": list(row.keys()),
            "Value": ["(missing)" if v is None or pd.isna(v) else str(v) for v in row.values()]}),
            hide_index=True)
    scope_caveats(bundle)


def main():
    st.title("Olist late-delivery risk: data product")
    missing = [p for p in (c.FEATURES_PATH, c.RECON_PATH, c.LOG_PATH, c.PREDICTIONS_PATH, c.MODEL_PATH)
               if not p.exists()]
    if missing:
        st.error("Prepared data not found. Run `python src/prepare.py` and `python src/train.py` first.")
        st.stop()
    df, recon = load_features(), load_recon()

    t1, t2, t3, t4 = st.tabs(["1. Data health", "2. EDA & subgroups",
                              "3. Model & decision lab", "4. Live scoring"])
    with t1:
        view_data_health(df, recon)
    with t2:
        view_eda(df)
    with t3:
        view_model_lab(load_log(), load_scored())
    with t4:
        view_live_scoring(load_bundle())


if __name__ == "__main__":
    main()