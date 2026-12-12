# CS-808 Project: Olist Late-Delivery Risk Pipeline & Dashboard

CS-808 Tools and Techniques for Data Science, Fall 2026. An end-to-end, locally reproducible data product: a leakage-safe pipeline that predicts, at purchase time, whether an Olist e-commerce order will be delivered after its estimated date, with automated tests, a four-view Streamlit dashboard, a System / Model Card and a Data Contract.

**What one row is:** one delivered order (96,470 rows). **Target:** `is_late` (delivery date after the estimated date). **Headline:** a leakage-safe, reproducible pipeline evaluated honestly on a held-out future period. The model is a modest improvement over the baseline (precision 5.6% at the validation-tuned threshold, against a 3.6% late rate), and we report that rather than tune on the test set; see `SYSTEM_CARD.md`.

## Quickstart (3-Command Local Reproduction)

```bash
pip install -r requirements.txt
python src/prepare.py && python src/train.py && pytest
streamlit run app.py
```

Every path in this repository is relative to the repository root, so another team can clone or unzip it and run all commands locally without edits. The pipeline runs completely offline once the dependencies are installed.

The same steps one line at a time (for PowerShell or any shell without `&&`):
```
pip install -r requirements.txt
python src/prepare.py
python src/train.py
pytest
streamlit run app.py
```
Notes:
- **Tested on:** Python 3.14.8 on Windows, with pandas 3.1.2, numpy 2.5.5, duckdb 2.0.1, pyarrow 26.0.1, scikit-learn 1.9.1, joblib 1.6.0, streamlit 1.68.0 and pytest 9.2.0. Other recent Python 3 versions are expected to work. The pytest suite takes about 10 seconds. Metrics could differ in the last decimals with other package versions.
- **Mac / Linux:** use `python3` and `pip3` if `python` is not found. If `pip` points at another Python, use `python -m pip install -r requirements.txt`.
- **Optional:** create a virtual environment first (`python -m venv .venv`, then `.venv\Scripts\activate` on Windows or `source .venv/bin/activate` on Mac/Linux). It is not required.
- Streamlit may ask for an email on its first run: press Enter. The dashboard opens at `http://localhost:8501`. Stop it with Ctrl+C.
- Training happens only in `python src/train.py`. The dashboard never retrains: it only loads the saved files in `outputs/`.
- Everything is deterministic (fixed seed 42, fixed chronological split), so the commands rebuild the same data and metrics.
- **Libraries:** `requirements.txt` lists every library the project imports (pandas, numpy, duckdb, pyarrow, scikit-learn, joblib, streamlit, pytest), each with a comment saying what it is used for.

## Repository Structure
```text
toolsandtechniques-cs808-project/
├── README.md              # Setup, quickstart, team contributions, AI disclosure
├── DATA_CONTRACT.md       # Grain, keys, dtypes, ranges, missingness policy, split
├── SYSTEM_CARD.md         # System / Model Card (limits, drift, ethics)
├── requirements.txt       # Python dependencies
├── pytest.ini             # pytest settings
├── app.py                 # 4-view interactive Streamlit dashboard (never retrains)
├── data/
│   └── raw/               # Immutable raw data: 9 Olist tables as lossless .csv.gz
├── src/
│   ├── __init__.py
│   ├── config.py          # Shared paths, seed, split dates, feature lists
│   ├── prepare.py         # DuckDB SQL prep -> outputs/features.parquet
│   └── train.py           # Leakage-safe sklearn Pipeline -> model bundle + experiment log
├── tests/
│   └── test_pipeline.py   # 13 pytest tests: schema, leakage, pipeline smoke checks
└── outputs/               # Generated: features.parquet, row_reconciliation.json,
                           # model_bundle.joblib, experiment_log.json, predictions.parquet
```

## Data
- **Source:** Olist Brazilian E-Commerce Public Dataset on Kaggle (https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), licence **CC BY-NC-SA 4.0**. Used here for non-commercial coursework with attribution; derived data in `outputs/` is shared under the same licence.
- **Why the files are `.csv.gz`:** the nine original CSVs total about 126 MB, over the 50 MB guideline. So that the project runs completely offline after cloning, we include **all nine tables** as lossless gzip copies (about 44 MB in total). We verified with SHA-256 that every decompressed file is byte-identical to the original Kaggle CSV. `prepare.py` reads the `.gz` files directly, and nothing in `data/raw/` is ever edited.
- **Viewing the raw data:** you do not need to extract anything; the code reads the `.gz` files directly. To preview a table, run `python -c "import pandas as pd; print(pd.read_csv('data/raw/olist_orders_dataset.csv.gz').head())"` from the project folder, or extract a file with any unzip tool.
- **Used / not used:** orders, items, customers, sellers, products, payments and the category translation are used. `olist_order_reviews` is deliberately not used (a review is written after delivery, so it would leak the outcome) and `olist_geolocation` is not needed.
- Full details (grain, keys, joins, types, ranges, missing-value policy, known issues): `DATA_CONTRACT.md`.

## Pipeline
1. **`src/prepare.py`**: DuckDB SQL. Keys are checked unique, items and payments are aggregated to one row per order, joins are checked not to change the row count, sentinels (weight 0, payment `not_defined`) become NaN, and seller history is computed from earlier deliveries only. Row counts are logged to `outputs/row_reconciliation.json` (99,441 raw, 96,478 delivered, 96,470 with a delivery date, 96,470 final).
2. **`src/train.py`**: chronological split (train before 2018-03-01, validation to 2018-05-31, test from 2018-06-01). All imputation, scaling and one-hot encoding sit inside one scikit-learn `Pipeline`, fitted on the training split only. A majority-class baseline, logistic regression and HistGradientBoosting are compared under identical preprocessing. The model is selected on validation PR-AUC and the threshold is tuned on validation only; the test split is evaluated once per frozen model. It saves `model_bundle.joblib` and `experiment_log.json` (timestamp, parameters, split dates, metrics, input data hash).
3. **`tests/test_pipeline.py`**: 13 tests: schema and keys, ranges and sentinels, row reconciliation, dtypes, foreign keys against the raw files, time-split overlap, forbidden features, seller history recomputed from raw data, and saved-model smoke tests including missing and unseen values.

## Results (test split, June to August 2018)
| Model | PR-AUC | ROC-AUC | Precision | Recall |
|---|---:|---:|---:|---:|
| Majority baseline | 0.036 | 0.500 | 0.000 | 0.000 |
| Logistic regression (selected, threshold 0.114) | 0.058 | 0.660 | 0.056 | 0.377 |
| HistGradientBoosting (not selected) | 0.087 | 0.742 | 0.086 | 0.542 |

The late rate differs a lot between periods (train 6.6%, validation 10.1%, test 3.6%). The selected model beats the baseline only modestly, and under an assumed 5:1 miss-to-false-alarm cost it would not pay off on the test period. We report this rather than tune on the test set. See `SYSTEM_CARD.md`.

## Dashboard (`streamlit run app.py`)
1. **Data health:** source and grain, row reconciliation, missingness by column and month, live Data Contract checks.
2. **EDA & subgroups:** filters (months, split, state, category), KPIs with denominators, four charts.
3. **Model & decision lab:** baseline vs models on validation and test, confusion matrix, threshold slider with precision/recall/cost, subgroup error audit.
4. **Live scoring:** single-order form or CSV upload using the saved model. Impossible values are rejected with a reason, missing or unusual values are scored with a warning, and the scope caveats from the System Card are shown.

## Team Member Contributions

| Member Name | Roll / ID | Primary Ownership (Data/SQL, Pipeline/Tests, Dashboard, System Card) |
|---|---|---|
| Zahra Batool | 582384 | Data/SQL: `DATA_CONTRACT.md`, `src/config.py`, `src/prepare.py`; schema and contract tests; Dashboard View 1 and 4; README;`SYSTEM_CARD.md`|
| Alishba | 580184 | Pipeline/Tests: `src/train.py`, experiment log; leakage and smoke tests; Dashboard View 3 |
| Sujata Lohana | 583659 | Dashboard: `app.py` shell, View 2; packaging, GitHub and the fresh-environment test |

## AI Assistance Disclosure
We used an AI assistant (Claude, by Anthropic) and chatgpt for assistance: to plan the work against the course specification and to debug the code. All commands were run on our own machines, the outputs were checked against the raw data (including independent recomputation in the tests), and the numbers in the documents come from our own runs. No metrics are hardcoded and no test is bypassed. Every team member can independently explain every script, SQL query, test and chart in the Week 15 viva.

## Limitations (details in `SYSTEM_CARD.md`)
Weak predictive signal; one Brazilian marketplace, 2016 to 2018; only delivered orders are labelled; the model leans heavily on customer state and category, so flags must never be used to penalise sellers or customers.