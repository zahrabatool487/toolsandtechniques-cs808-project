# System / Model Card: Olist Late-Delivery Risk Model

## 1. Intended Use & Users
- **Decision supported:** Flag orders at purchase time that are likely to be delivered after their estimated date, so an operations analyst can prioritise review (for example, checking carrier choice or setting customer expectations).
- **Primary users:** Data and operations analysts using the 4-tab Streamlit app (data health, EDA, model and decision lab, live scoring).
- **Explicit out-of-scope / refused use case:** This system must NOT be used to penalise, suspend, rank or deny service to individual sellers or customers (for example, automatically cancelling an order or lowering a seller's standing because of its risk score). It must not be used in a commercial product (the data licence, CC BY-NC-SA 4.0, is non-commercial), and it must not be applied to other marketplaces or later periods without re-validation.

## 2. Data Coverage & Known Biases
- **Source and time span:** Olist Brazilian E-Commerce Public Dataset (Kaggle). 96,470 delivered orders, purchases from 2016-09-15 to 2018-08-29, one marketplace in Brazil. The data is old and 2016 has very few orders.
- **Coverage gaps:** Only orders with status "delivered" and a delivery date are labelled. The 2,971 other orders (about 3%: canceled, unavailable, shipped and similar, plus 8 delivered orders with no date) are excluded, so the model only learns from orders that completed. Whether this biases results cannot be measured.
- **Observed in the data:** The monthly late rate ranges from about 1% to 19%, and the cause cannot be determined from this data. Average promised delivery time also falls from between about 23 and 28 days in most months to 15.8 days in August 2018; this fall is present across all orders, not only the delivered ones, so it is not caused by our filter, and the reason is not in the data.

## 3. Modeling, Validation & Baseline Comparison
- **Split protocol:** Chronological on purchase time, fixed before modeling. Train before 2018-03-01 (57,317 orders, 6.6% late), validation 2018-03-01 to 2018-05-31 (20,550, 10.1% late), test from 2018-06-01 (18,603, 3.6% late).
- **Leakage controls:** Only information known at purchase time is used. All imputation, scaling and encoding sit inside one scikit-learn `Pipeline` fitted on training data only. Seller history uses only orders delivered before the current order was purchased. Reviews and delivery fields are never features. `pytest` checks the split order, the feature list and seller history.
- **Baseline vs. final pipeline:** The model was selected on validation PR-AUC, with the decision threshold t* = 0.114 tuned on validation only. Test was evaluated once per frozen model.

| Model | Test PR-AUC | Test ROC-AUC | Precision | Recall |
|---|---:|---:|---:|---:|
| Majority baseline | 0.0361 | 0.500 | 0.000 | 0.000 |
| Logistic regression (selected, t* = 0.114) | 0.0583 | 0.660 | 0.056 | 0.377 |
| HistGradientBoosting (not selected) | 0.0874 | 0.742 | 0.086 | 0.542 |

- **Reading the result:** The selected model beats the baseline only modestly: about 1 in 18 flagged test orders was actually late. HistGradientBoosting scored higher on test but lower on validation, so we kept the validation-based choice rather than switching after seeing test.
- **Cost view:** The dashboard's Decision Lab compares the model's cost with flagging nothing and flagging everything under an assumed ratio (default: a missed late order costs 5 false alarms; an assumption, not a measured value). On the test split at t* and 5:1, the model flagged 4,546 of 18,603 orders (24.4%) and caught 253 of 672 late orders (37.6%), with 4,293 false alarms and 419 misses. Its cost was 6,388 false-alarm units (0.343 per order), against 3,360 (0.181) for flagging nothing and 17,931 (0.964) for flagging everything. Under this assumption, acting on the flags would not pay off on the test period; the model only beats flagging nothing if a missed late order costs more than about 17 false alarms (4,293 / 253).
- **Possible improvements (not done in this version):** features from the geolocation table such as seller-to-customer distance, more seller-history features, and a threshold chosen for the late rate expected in deployment. Any of these should be selected on validation data only.

## 4. Subgroup Error & Failure Modes
- **Worst-performing subgroups (test, selected model, t* = 0.114; only the 8 largest customer states and categories were examined):** Flag rates differ far more than late rates do. RJ (3.2% late) was flagged 55% of the time, BA (4.5% late) 62% and SC (1.7% late) 52%, against SP (4.7% late) 11% and MG (1.0% late) 7%. In the heavily flagged states most flags are false alarms (precision RJ 4.6%, BA 5.9%, SC 1.6%, no better than SC's late rate). Where flagging is rare, late orders are missed: recall was 22.5% in SP, 9.5% in MG and 0% in PR (16 late orders). Categories behave similarly (`bed_bath_table`: 31% flagged, precision 6.5%, late rate 2.5%). Small groups have few late orders, so their figures are noisy (for example CE shows 100% recall from a single late order). The cause of the state differences has not been determined.
- **Regime failure (time):** The threshold was tuned on a validation period with a 10.1% late rate, but the test period's late rate is 3.6%. At t* the model therefore flagged 24.4% of test orders, most of them false alarms.
- **What drives the scores:** In the saved logistic regression the largest coefficients are customer-state indicators (MG -1.24 and PR -1.13 lower the risk score; AL +1.34 and MA +0.66 raise it), followed by product category and payment type. Among numeric inputs the strongest is promised delivery time (-0.49: a longer promised time lowers the score), then same-state seller and customer (-0.39), then the seller's earlier late rate (+0.11). Flags therefore reflect region and category more than order-level signals. These are statistical patterns, not causes, and coefficients for small states may be unstable.
- **Input edge cases:** Tab 4 checks every input against the Data Contract ranges. Impossible values (a non-positive price, an hour outside 0 to 23, more sellers than items, a late rate for a seller with no history, non-numeric text) are rejected with a plain explanation and are not scored. Missing optional values, categories never seen in training and values outside the training range are scored with a visible warning that the score is less reliable. In CSV mode each row is checked separately: bad rows are rejected with a reason, the rest are scored, and results can be downloaded.

## 5. Drift Monitoring & Maintenance Plan
- **What could break after deployment:** The late rate shifts a lot between months, so a fixed threshold can over- or under-flag. Seasonal peaks, carrier changes, changes in how estimated dates are set, new product categories and changes in missing fields could all degrade the model.
- **Label delay:** An order's late/on-time label is known only after delivery (days to weeks), so outcome checks lag. Input and flag-rate checks need no labels and run first, as an early warning.
- **Proposed monthly triggers (starting values, to be tuned on real operating data):**
  - Inputs: mean promised delivery days moves more than 20% from the training mean (about 24 days); more than 5% of orders have a missing or unseen category (1.4% in the prepared data).
  - Flag rate: the share of orders flagged at t* moves more than 10 percentage points from the 24.4% seen on test.
  - Outcomes (once labels arrive): the monthly late rate falls outside about 1% to 19% (the range seen in the data), or precision or PR-AUC at t* over a rolling window is no better than that window's late rate (no better than guessing).
  - Data checks: any failing `pytest` check, such as a new order status, a schema change or an impossible value.
- **Response and retraining:** When a trigger fires, investigate first. To retrain, add newer delivered orders, set new chronological cutoffs, and run `python src/prepare.py && python src/train.py && pytest`. All tests must pass and row reconciliation must be consistent. Accept the new model only if it beats the majority baseline on the new validation window, re-tune the threshold on validation only, and keep the previous model file until the new one is accepted.

## 6. Ethical & Privacy Considerations
- Customers and sellers appear only as pseudonymous IDs. The dashboard does not save uploaded files. State and category could act as proxies for region or seller type, and a model that flags more orders for some regions or sellers could unfairly burden them, which is why automated penalties are out of scope.
- False alarms and misses have unequal costs for different stakeholders (analyst time, customer experience, seller reputation). The dashboard's cost ratio is an assumption, not a measured value.
- The model's limits are stated in this card and shown in the dashboard: modest precision, drift, one marketplace, and 2016 to 2018 data only.