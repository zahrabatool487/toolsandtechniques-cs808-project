"""Reproducible data preparation: raw Olist CSVs -> outputs/features.parquet.

Run from the repository root:  python src/prepare.py
Grain: one row per delivered order. See DATA_CONTRACT.md for the rules.
"""
import hashlib
import json
import sys
from pathlib import Path

# Make "from src import config" work when running "python src/prepare.py".
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import duckdb  # noqa: E402

from src import config as c  # noqa: E402


def q1(con, sql):
    """Run a query and return its single value."""
    return con.execute(sql).fetchone()[0]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def require_unique(con, table, cols):
    """Stop with a clear error if a key that should be unique is not."""
    n = q1(con, f"SELECT COUNT(*) FROM {table}")
    d = q1(con, f"SELECT COUNT(*) FROM (SELECT DISTINCT {cols} FROM {table})")
    if n != d:
        raise ValueError(f"Key check failed: {table}({cols}) has {n} rows but {d} distinct keys")
    print(f"  key ok: {table}({cols}) is unique ({n:,} rows)")


def main():
    c.OUT_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()  # in-memory database
    recon = {}

    # ---- Stage 1: load raw tables and check the keys promised in DATA_CONTRACT.md ----
    print("Stage 1: load raw tables and check keys")
    for name, path in c.RAW_FILES.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing raw file: {path}")
        con.execute(
            f"CREATE OR REPLACE VIEW {name} AS "
            f"SELECT * FROM read_csv('{path.as_posix()}', header = true, sample_size = -1)"
        )
    require_unique(con, "orders", "order_id")
    require_unique(con, "customers", "customer_id")
    require_unique(con, "sellers", "seller_id")
    require_unique(con, "products", "product_id")
    require_unique(con, "translation", "product_category_name")
    require_unique(con, "items", "order_id, order_item_id")
    recon["raw_orders"] = q1(con, "SELECT COUNT(*) FROM orders")
    recon["raw_items"] = q1(con, "SELECT COUNT(*) FROM items")
    recon["input_sha256"] = {k: sha256(p) for k, p in c.RAW_FILES.items()}

    # ---- Stage 2: keep delivered orders that have a delivery date; build the target ----
    print("Stage 2: filter orders and build the target")
    recon["status_delivered"] = q1(con, "SELECT COUNT(*) FROM orders WHERE order_status = 'delivered'")
    con.execute("""
        CREATE OR REPLACE TABLE orders_delivered AS
        SELECT
            order_id,
            customer_id,
            CAST(order_purchase_timestamp AS TIMESTAMP) AS purchase_ts,
            CAST(order_delivered_customer_date AS TIMESTAMP) AS delivered_ts,
            CAST(order_estimated_delivery_date AS TIMESTAMP) AS estimated_ts
        FROM orders
        WHERE order_status = 'delivered' AND order_delivered_customer_date IS NOT NULL
    """)
    recon["delivered_with_date"] = q1(con, "SELECT COUNT(*) FROM orders_delivered")

    # ---- Stage 3: items -> one row per order (join checks: no row multiplication) ----
    print("Stage 3: aggregate items to one row per order")
    con.execute("""
        CREATE OR REPLACE TABLE items_enriched AS
        SELECT
            it.order_id,
            it.order_item_id,
            it.seller_id,
            it.price,
            it.freight_value,
            COALESCE(t.product_category_name_english, p.product_category_name) AS category,
            NULLIF(p.product_weight_g, 0) AS weight_g,
            p.product_length_cm * p.product_height_cm * p.product_width_cm AS volume_cm3,
            s.seller_state
        FROM items it
        LEFT JOIN products p ON it.product_id = p.product_id
        LEFT JOIN translation t ON p.product_category_name = t.product_category_name
        LEFT JOIN sellers s ON it.seller_id = s.seller_id
    """)
    if q1(con, "SELECT COUNT(*) FROM items_enriched") != recon["raw_items"]:
        raise ValueError("Join check failed: items changed row count after joining products/sellers/translation")
    con.execute("""
        CREATE OR REPLACE TABLE items_agg AS
        SELECT
            order_id,
            COUNT(*) AS n_items,
            COUNT(DISTINCT seller_id) AS n_sellers,
            SUM(price) AS total_price,
            SUM(freight_value) AS total_freight,
            CASE WHEN COUNT(weight_g) = COUNT(*) THEN SUM(weight_g) END AS total_weight_g,
            CASE WHEN COUNT(volume_cm3) = COUNT(*) THEN SUM(volume_cm3) END AS total_volume_cm3,
            MAX(CASE WHEN order_item_id = 1 THEN category END) AS main_category,
            MAX(CASE WHEN order_item_id = 1 THEN seller_state END) AS seller_state,
            MAX(CASE WHEN order_item_id = 1 THEN seller_id END) AS main_seller_id
        FROM items_enriched
        GROUP BY order_id
    """)

    # ---- Stage 4: payments -> one row per order ----
    print("Stage 4: aggregate payments to one row per order")
    con.execute("""
        CREATE OR REPLACE TABLE payments_agg AS
        WITH ranked AS (
            SELECT
                order_id, payment_type, payment_installments,
                ROW_NUMBER() OVER (
                    PARTITION BY order_id
                    ORDER BY payment_value DESC, payment_sequential ASC
                ) AS rn
            FROM payments
        )
        SELECT
            order_id,
            MAX(payment_installments) AS max_installments,
            MAX(CASE WHEN rn = 1 THEN NULLIF(payment_type, 'not_defined') END) AS main_payment_type
        FROM ranked
        GROUP BY order_id
    """)

    # ---- Stage 5: join everything onto the delivered orders (many-to-one only) ----
    print("Stage 5: join tables and check row counts")
    con.execute("""
        CREATE OR REPLACE TABLE joined AS
        SELECT
            o.order_id, o.purchase_ts, o.delivered_ts, o.estimated_ts,
            cu.customer_state,
            ia.n_items, ia.n_sellers, ia.total_price, ia.total_freight,
            ia.total_weight_g, ia.total_volume_cm3,
            ia.main_category, ia.seller_state, ia.main_seller_id,
            pa.main_payment_type, pa.max_installments
        FROM orders_delivered o
        LEFT JOIN customers cu ON o.customer_id = cu.customer_id
        LEFT JOIN items_agg ia ON o.order_id = ia.order_id
        LEFT JOIN payments_agg pa ON o.order_id = pa.order_id
    """)
    recon["post_join"] = q1(con, "SELECT COUNT(*) FROM joined")
    if recon["post_join"] != recon["delivered_with_date"]:
        raise ValueError("Join check failed: joining changed the number of orders")
    recon["dropped_no_items"] = q1(con, "SELECT COUNT(*) FROM joined WHERE n_items IS NULL")
    con.execute("""
        CREATE OR REPLACE TABLE base AS
        SELECT
            *,
            CAST(CAST(delivered_ts AS DATE) > CAST(estimated_ts AS DATE) AS INTEGER) AS is_late
        FROM joined
        WHERE n_items IS NOT NULL
    """)
    recon["post_cleaning"] = q1(con, "SELECT COUNT(*) FROM base")

    # ---- Stage 6: seller history using ONLY orders delivered before this purchase ----
    print("Stage 6: seller history (past orders only)")
    con.execute("""
        CREATE OR REPLACE TABLE seller_hist AS
        SELECT
            a.order_id,
            COUNT(b.order_id) AS seller_hist_n,
            AVG(b.is_late) AS seller_hist_late_rate
        FROM base a
        LEFT JOIN base b
            ON a.main_seller_id = b.main_seller_id
           AND b.delivered_ts < a.purchase_ts
        GROUP BY a.order_id
    """)
    if q1(con, "SELECT COUNT(*) FROM seller_hist") != recon["post_cleaning"]:
        raise ValueError("Join check failed: seller history changed the number of orders")

    # ---- Stage 7: final feature table (missing values stay NULL, never zero-filled) ----
    print("Stage 7: build the feature table")
    con.execute(f"""
        CREATE OR REPLACE TABLE features AS
        SELECT
            b.order_id,
            b.purchase_ts AS order_purchase_timestamp,
            b.is_late,
            CASE WHEN b.purchase_ts < TIMESTAMP '{c.TRAIN_END}' THEN 'train'
                 WHEN b.purchase_ts < TIMESTAMP '{c.VAL_END}' THEN 'val'
                 ELSE 'test' END AS split,
            b.n_items, b.n_sellers, b.total_price, b.total_freight,
            b.total_weight_g, b.total_volume_cm3,
            b.main_category, b.seller_state, b.customer_state,
            CASE WHEN b.seller_state IS NULL OR b.customer_state IS NULL THEN NULL
                 ELSE CAST(b.seller_state = b.customer_state AS INTEGER) END AS same_state,
            date_diff('day', CAST(b.purchase_ts AS DATE), CAST(b.estimated_ts AS DATE)) AS est_days,
            dayofweek(b.purchase_ts) AS purchase_dow,
            hour(b.purchase_ts) AS purchase_hour,
            month(b.purchase_ts) AS purchase_month,
            b.main_payment_type, b.max_installments,
            h.seller_hist_n, h.seller_hist_late_rate
        FROM base b
        JOIN seller_hist h ON b.order_id = h.order_id
        ORDER BY b.order_id
    """)
    recon["final_rows"] = q1(con, "SELECT COUNT(*) FROM features")
    if recon["final_rows"] != recon["post_cleaning"]:
        raise ValueError("Final check failed: feature table row count differs from cleaned orders")
    require_unique(con, "features", "order_id")

    rows = con.execute(
        "SELECT split, COUNT(*), AVG(is_late) FROM features GROUP BY split ORDER BY split"
    ).fetchall()
    recon["split_summary"] = {
        s: {"rows": int(n), "late_rate": round(float(r), 4)} for s, n, r in rows
    }

    # ---- Stage 8: save outputs ----
    con.execute(f"COPY features TO '{c.FEATURES_PATH.as_posix()}' (FORMAT PARQUET)")
    with open(c.RECON_PATH, "w") as f:
        json.dump(recon, f, indent=2)

    print("\nRow reconciliation")
    for k in ["raw_orders", "status_delivered", "delivered_with_date",
              "post_join", "dropped_no_items", "post_cleaning", "final_rows"]:
        print(f"  {k:22s} {recon[k]:>8,}")
    print("Split summary:", recon["split_summary"])
    print(f"\nWrote {c.FEATURES_PATH}")
    print(f"Wrote {c.RECON_PATH}")


if __name__ == "__main__":
    main()