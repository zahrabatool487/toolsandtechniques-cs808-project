# Data Contract: Olist Late-Delivery Prediction

## 1. Provenance & License
- **Source(s):** Olist Brazilian E-Commerce Public Dataset, published by Olist on Kaggle (https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). Nine CSV tables are stored unchanged (lossless gzip) in `data/raw/`; nothing in `data/raw/` is ever edited. Not used: `olist_order_reviews` (written after delivery, so it would leak the outcome) and `olist_geolocation` (not needed).
- **License / Usage Terms:** CC BY-NC-SA 4.0 (as shown on the Kaggle dataset page). Used here for non-commercial coursework with attribution. `data/raw/` holds lossless gzip copies and `outputs/` holds derived data, shared under the same licence.
- **Collection Period & Coverage:** Orders purchased 2016-09-04 to 2018-10-17 (99,441 raw orders). The prepared table keeps delivered orders only: 96,470 orders purchased 2016-09-15 to 2018-08-29. One Brazilian marketplace; customers and sellers are pseudonymous IDs.

## 2. Table Grain & Keys
- **Primary Grain:** 1 row = 1 delivered order (`order_status = 'delivered'`, a non-missing delivery date, and at least one order item).
- **Primary Key:** `order_id`, 100% unique after `src/prepare.py` (asserted in the script and by `pytest`).
- **Target:** `is_late = 1` if the delivery calendar date is after the estimated delivery calendar date, else 0. Delivering on the estimated day counts as on time.
- **Join Strategy:** `src/prepare.py` uses DuckDB SQL. Items and payments are first aggregated to one row per order, then joined to orders, so the final table has exactly one row per order.

| Raw table | Key | Joined to | Mode |
|---|---|---|---|
| orders | `order_id` (unique) | customers via `customer_id` | LEFT JOIN, many-to-one |
| customers | `customer_id` (unique) | orders | |
| order_items | (`order_id`, `order_item_id`) unique | products, sellers, translation, then aggregated per `order_id` | LEFT JOINs, many-to-one; then one-to-one onto orders |
| products / sellers | `product_id` / `seller_id` (unique) | order_items | many-to-one |
| translation | `product_category_name` (unique) | products | many-to-one |
| payments | no unique key | aggregated per `order_id`, then joined to orders | one-to-one |

  Join validation: every dimension key is asserted unique; the row count must not change after any join (the script stops with an error otherwise); foreign keys are checked against the raw files by `pytest` (orphan-row audit). Seller history is a self-join using only orders delivered strictly before the current order's purchase time.
- **Split (chronological, fixed before any modeling):**

| Split | `order_purchase_timestamp` | Rows | Late rate |
|---|---|---:|---:|
| Train | before 2018-03-01 | 57,317 | 6.6% |
| Validation | 2018-03-01 to 2018-05-31 | 20,550 | 10.1% |
| Test | from 2018-06-01 | 18,603 | 3.6% |

- **Row reconciliation** (logged to `outputs/row_reconciliation.json`):

| Stage | Rows |
|---|---:|
| Raw orders | 99,441 |
| Status = delivered | 96,478 |
| With a delivery date | 96,470 |
| After joins (post-join) | 96,470 |
| Dropped for having no items | 0 |
| Final prepared table | 96,470 |

## 3. Schema, Ranges & Missingness Policy
Prepared table `outputs/features.parquet`, 22 columns. Missing values stay NaN in this table; imputation happens only inside the model Pipeline, fitted on the training split. A missing-value flag column is added for each numeric column that had missing values in the training split. Nothing is silently zero-filled.

| Column | Dtype | Role | Valid Range / Allowed Values | Missing Policy |
|---|---|---|---|---|
| `order_id` | string | Primary key | unique | Not nullable |
| `order_purchase_timestamp` | datetime | Time key | 2016-09-04 to 2018-10-17 | Not nullable |
| `is_late` | integer | Binary target | {0, 1} | Not nullable; orders with no delivery date are excluded and logged |
| `split` | string | Split label | {train, val, test} | Not nullable |
| `n_items` | integer | Numeric feature | >= 1 | Not nullable |
| `n_sellers` | integer | Numeric feature | 1 to `n_items` | Not nullable |
| `total_price` | float | Numeric feature | > 0 | Not nullable |
| `total_freight` | float | Numeric feature | >= 0 (free shipping is valid) | Not nullable |
| `total_weight_g` | float | Numeric feature | > 0 or NaN | Weight 0 is a sentinel, converted to NaN; median imputed on train only, plus a missing flag |
| `total_volume_cm3` | float | Numeric feature | > 0 or NaN | Kept as NaN; median imputed on train only, plus a missing flag |
| `main_category` | string | Categorical feature | English category name | Kept as NaN; filled with "missing" inside the Pipeline |
| `seller_state` | string | Categorical feature | state code | Kept as NaN if missing (none are in the data); filled with "missing" inside the Pipeline |
| `customer_state` | string | Categorical feature | state code | Kept as NaN if missing (none are in the data); filled with "missing" inside the Pipeline |
| `same_state` | float (0/1) | Numeric feature | 0, 1 or NaN | NaN if either state is missing (none are in the data); median imputed on train only |
| `est_days` | integer | Numeric feature | 1 to 200 | Not nullable |
| `purchase_dow` | integer | Numeric feature | 0 to 6 (DuckDB `dayofweek` code) | Not nullable |
| `purchase_hour` | integer | Numeric feature | 0 to 23 | Not nullable |
| `purchase_month` | integer | Numeric feature | 1 to 12 | Not nullable |
| `main_payment_type` | string | Categorical feature | credit_card, boleto, voucher, debit_card | Sentinel `not_defined` and orders with no payment stay NaN; filled with "missing" inside the Pipeline |
| `max_installments` | float | Numeric feature | >= 0 | NaN when the order has no payment row; median imputed on train only, plus a missing flag |
| `seller_hist_n` | integer | Numeric feature | >= 0 | Not nullable (0 = seller has no earlier delivered order) |
| `seller_hist_late_rate` | float | Numeric feature | 0.0 to 1.0 or NaN | NaN (never 0) when the seller has no earlier delivered order; median imputed on train only, plus a missing flag |

- **Leakage rule:** only information available at purchase time may be a feature. Forbidden (they reveal the outcome): `order_status`, `order_approved_at`, carrier and delivery timestamps, and all review data. The main seller and category come from the order's first item (`order_item_id = 1`), a deterministic rule. Seller history uses only orders delivered strictly before this order's purchase time.

## 4. Known Data Quality Issues
- **Sentinels:** `product_weight_g = 0` (4 products) is converted to NaN; payment type `not_defined` (3 payment rows) is converted to NaN.
- **Missing values (raw):** 775 orders have no items (none of the 96,470 orders kept in the prepared table is among them); 160 orders have no approval time (not used as a feature); 8 orders marked "delivered" have no delivery date (excluded); 610 products have no category; 2 products have missing weight and dimensions; 1 order has no payment row; 1,278 orders involve more than one seller.
- **Missing values (prepared table):** `seller_hist_late_rate` 5,281 (5.5%, no earlier orders for that seller); `main_category` 1,359 (1.4%); `total_weight_g` 22; `total_volume_cm3` 16; `main_payment_type` and `max_installments` 1 each. All other columns, including `seller_state`, `customer_state` and `same_state`, have no missing values.
- **Selection bias:** only orders with status "delivered" and a delivery date are labelled and kept. The 2,971 orders excluded (about 3% of all orders: other statuses, plus 8 delivered orders with no date) have no outcome, so the model only learns from orders that completed. Whether this biases results cannot be measured.
- **Coverage:** very few delivered orders in 2016 (prepared table: 1 in September, 265 in October, none in November, 1 in December); volume grows through 2017.
- **Label drift:** the monthly late rate varies from about 1% to 19% (months with at least 250 orders). The cause cannot be determined from this data.
- **Shift in promised delivery time:** average promised time (estimated date minus purchase date) is between about 23 and 28 days in most months from March 2017 to June 2018, then falls to 20.3 days in July 2018 (median 20) and 15.8 days in August 2018 (median 14, against 28 in June). The fall is also present across all orders in the raw table, not only the delivered ones (15.8 days for all August orders and for delivered ones alike), so it is not an effect of our delivered-only filter. The reason for the shorter promises is not in the data.