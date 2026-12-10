# Tata Play Subscriber Retention & Support Copilot

## Overview

This project aims to analyse subscriber data, predict customer churn, identify revenue at risk and automate customer support using Python, SQL, Machine Learning and RAG.

## Reproduce

1. `python -m venv .venv`
2. `.\.venv\Scripts\Activate.ps1`
3. `pip install -r requirements.txt`
4. `python generate_data.py`
5. `python data_cleaning.py`
6. `python database.py`
7. `python sql/run_queries.py`

## Part A — Data Foundation

### 1. Raw Data Audit

| Metric | Count |
|---|---:|
| Raw subscriber rows | 2415 |
| Subscriber columns | 17 |
| Duplicate subscriber rows | 15 |
| Distinct subscribers | 2400 |
| Missing age | 99 |
| Invalid age | 6 |
| Missing payment mode | 116 |
| Raw city spellings | 22 |
| Raw auto-renew spellings | 6 |
| Missing next-cycle recharge | 516 |
| Raw recharge rows | 13055 |
| Recharge columns | 6 |
| Duplicate recharge rows | 60 |
| Distinct recharge IDs | 12995 |
| Non-numeric recharge amounts | 366 |
| Unknown subscriber IDs | 10 |

### 2. Subscriber Data Cleaning
#### Subscriber Table Audit

Shape: 2415 rows × 17 columns

| Column | Data Type | Missing Count | Missing % |
|---|---|---:|---:|
| subscriber_id | str | 0 | 0.00 |
| city | str | 0 | 0.00 |
| plan_id | str | 0 | 0.00 |
| tenure_months | int64 | 0 | 0.00 |
| age | float64 | 99 | 4.10 |
| payment_mode | str | 116 | 4.80 |
| auto_renew | str | 0 | 0.00 |
| add_on_count | int64 | 0 | 0.00 |
| monthly_recharge_inr | int64 | 0 | 0.00 |
| hours_watched_per_week | float64 | 0 | 0.00 |
| hd_hours_per_week | float64 | 0 | 0.00 |
| sports_hours_per_week | float64 | 0 | 0.00 |
| channels_watched | int64 | 0 | 0.00 |
| support_calls_90d | int64 | 0 | 0.00 |
| closure_request_logged | str | 0 | 0.00 |
| next_cycle_recharge_inr | float64 | 516 | 21.37 |
| churned | int64 | 0 | 0.00 |

#### Recharge Table Audit

Shape: 13055 rows × 6 columns

| Column | Data Type | Missing Count | Missing % |
|---|---|---:|---:|
| recharge_id | str | 0 | 0.00 |
| subscriber_id | str | 0 | 0.00 |
| recharge_date | str | 0 | 0.00 |
| amount_inr | str | 0 | 0.00 |
| status | str | 0 | 0.00 |
| channel | str | 0 | 0.00 |


- Removed exact duplicate rows.
- Standardised city names using trimming, case normalisation and city mapping.
- Standardised auto-renew values to Yes and No.
- Converted invalid age values outside 10–100 into missing values.
- Retained missing values without imputation.

Reference cleaning results:

| Metric | Count |
|---|---:|
| Clean subscribers | 2400 |
| Missing age | 104 |
| Missing payment mode | 114 |
| Auto-renew Yes | 1045 |
| Auto-renew No | 1355 |
| Churned subscribers | 514 |
| Churn rate | 21.42% |

City-wise subscriber counts:

| City | Subscribers |
|---|---:|
| Mumbai | 524 |
| Delhi | 436 |
| Chennai | 391 |
| Bengaluru | 386 |
| Hyderabad | 262 |
| Pune | 245 |
| Kolkata | 156 |

### 3. Recharge Data Cleaning

- Removed 60 duplicate rows.
- Removed 10 recharge records with unknown subscriber IDs.
- Standardised recharge status.
- Rebuilt 364 invalid recharge amounts.
- Converted recharge dates to date format.

Reference cleaning results:

| Metric | Value |
|---|---:|
| Clean recharge rows | 12985 |
| Successful recharges | 11442 |
| Failed recharges | 1422 |
| Pending recharges | 121 |
| Total successful revenue (INR) | 6457573 |

Missing values were not imputed in Part A because imputation must be performed inside the Machine Learning pipeline after the train-test split to prevent data leakage.

### 4. Database

The cleaned subscriber, recharge and plan tables were stored in the SQLite database `data/tataplay.db`.

SQL queries are saved in `sql/queries.sql`.

### Q1 — Revenue by Plan

| Plan | Revenue (INR) | Average Amount | Subscribers |
|---|---:|---:|---:|
| Premium | 1471199 | 860.35 | 339 |
| Standard | 1323622 | 492.60 | 559 |
| Standard HD | 1283471 | 645.61 | 407 |
| Premium Plus | 1262398 | 1075.30 | 228 |
| Basic | 782554 | 326.61 | 493 |
| Basic Lite | 334329 | 224.83 | 298 |

The Premium plan generated the highest revenue.

The Premium plan revenue was also checked using pandas groupby.

### Q2 — Subscribers with No Successful Recharges

- Total subscribers: 76
- Subscribers with zero tenure: 68

LEFT JOIN retains subscribers even when they have no matching successful recharge records. INNER JOIN would exclude these subscribers and silently hide all 76 records.

### Q3 — City-wise Ranking

| City | RANK = 1 | ROW_NUMBER = 1 |
|---|---:|---:|
| Bengaluru | 10 | 1 |
| Chennai | 10 | 1 |
| Delhi | 5 | 1 |
| Hyderabad | 5 | 1 |
| Kolkata | 2 | 1 |
| Mumbai | 6 | 1 |
| Pune | 4 | 1 |

First four rows for Kolkata:

| Subscriber | Revenue | Rank | Dense Rank | Row Number |
|---|---:|---:|---:|---:|
| TP00074 | 6876 | 1 | 1 | 1 |
| TP00917 | 6876 | 1 | 1 | 2 |
| TP00143 | 6582 | 3 | 2 | 3 |
| TP01355 | 6582 | 3 | 2 | 4 |

RANK is suitable for identifying all top spenders because it preserves ties; ROW_NUMBER selects only one subscriber, while DENSE_RANK also correctly identifies all rank-1 subscribers but differs in subsequent rankings.

### Q4 — Running Total

Subscriber ID: TP00010

| Recharge ID | Date | Amount | Running Total |
|---|---|---:|---:|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1494 |
| R000057 | 2026-02-15 | 498 | 1992 |
| R000058 | 2026-03-13 | 498 | 2490 |

Total successful recharges: 5

Final running total: INR 2490
## Part B — Churn Prediction 

### 1. Problem Framing

| Question | Answer |
|---|---|
| Business decision | Identify subscribers who are likely to churn. |
| Who takes action? | The retention team contacts high-risk subscribers and offers retention deals. |
| Target variable | churned |
| Problem type | Supervised binary classification |
| False negative cost | INR 1,200 |
| False positive cost | INR 300 |

Total subscribers: 2,400  
Churned subscribers: 514  
Churn rate: 21.42%

### 2. Feature Engineering and Data Splitting

Three recharge features were created:

- n_success_6m
- n_failed_6m
- recency_days

The modelling dataset contains 12 numerical and 4 categorical features.

| Dataset | Subscribers | Churned |
|---|---:|---:|
| Training | 1440 | 308 |
| Validation | 480 | 103 |
| Testing | 480 | 103 |

The training set is used for learning model parameters, the validation set for threshold and model selection, and the test set for final performance evaluation.

#### Data Leakage Experiment

The following columns were excluded from the final models because they are unavailable at prediction time:

- closure_request_logged
- next_cycle_recharge_inr

| Model | Accuracy | F1-score |
|---|---:|---:|
| With leakage | 0.9833 | 0.9612 |
| Without leakage | 0.8229 | 0.5143 |

Data leakage produces misleadingly high performance because the model receives information about future outcomes. Such a model cannot reliably predict churn in production.

### 3. Data Preprocessing

Numerical features were processed using median imputation and StandardScaler. Categorical features were processed using most-frequent imputation and OneHotEncoder.

| Statistic | Result |
|---|---:|
| Original input features | 16 |
| Transformed features | 31 |
| Learned median age | 38.0 |
| Training tenure mean | 22.6528 |
| Full dataset tenure mean | 22.46 |
| Missing values after transformation | 0 |

The training mean differs from the full dataset mean because the scaler learns statistics from training rows only.

### 4. Baseline, Models and Overfitting

| Metric | Result |
|---|---:|
| Majority baseline accuracy | 0.7854 |
| Majority baseline F1 | 0.0000 |
| Random Forest training accuracy | 1.0000 |
| Random Forest validation F1 | 0.5143 |

Decision Tree depth was evaluated from 1 to 10.

[Insert corrected Decision Tree depth table and individual model validation metrics.]

Increasing tree depth allows the model to learn more complex patterns, including noise. A widening gap between training accuracy and validation performance indicates overfitting.

### 5. Hyperparameter Tuning

GridSearchCV was performed using StratifiedKFold with five folds, shuffle enabled, random_state=42 and F1-score as the scoring metric.

#### Logistic Regression

| Parameter | Result |
|---|---:|
| Best C | 100 |
| Best mean CV F1 | 0.5073 |
| Standard deviation | 0.0352 |

#### Random Forest

| Parameter | Result |
|---|---|
| n_estimators candidates | 50, 100, 150 |
| max_depth candidates | 3, 4, 5, 6, 8 |
| max_features candidates | 3
## Part C — Segments, Spend Model and Revenue at Risk

### Customer Segmentation

K-means clustering was performed using tenure, weekly viewing hours and monthly recharge amount. StandardScaler was used before clustering.

Four customer segments were selected:

- Premium
- At-Risk
- Regular
- Loyal

### Spend Prediction

Linear Regression, Ridge and Lasso models were implemented to predict next-cycle recharge amounts. Cross-validation was used to select regularization parameters.

### Revenue at Risk

Revenue at risk was calculated by multiplying churn probability by predicted next-cycle recharge.

| Metric | Result |
|---|---:|
| Priority subscribers | 15 |
| Total revenue at risk | INR 8,716.53 |
| Actual churners | 12 |
| Minimum required churners | 9 |
| Priority list churn rate | 80% |

The priority list uses test-set subscribers whose outcomes are already known. It demonstrates the method rather than providing a forward-looking evaluation.

## Part D — Support Copilot

### LLM Client

| Test | Result |
|---|---|
| Missing authorization | 401 |
| Incorrect URL | 404 |
| Token limit | Truncation detected |
| Successful requests | 30 |
| Recovered rate limits | 3 |
| Total API requests | 33 |

The client supports exponential backoff and offline mock execution. Live mode can be configured using LLM_MODE, LLM_URL and LLM_API_KEY environment variables.

### Ticket Classification

| Prompt | Correct predictions | Accuracy |
|---|---:|---:|
| Zero-shot | 123/146 | 84.25% |
| Few-shot | 142/146 | 97.26% |

Few-shot prompting improved classification accuracy by providing labelled examples.

### Structured Ticket Extraction

Pydantic validation and retry handling were implemented.

| Metric | Result |
|---|---:|
| Total tickets | 150 |
| Valid extractions | 146 |
| Manual review | 4 |
| Extraction success rate | 97.33% |

Invalid responses are retried, and unresolved tickets are sent for manual review.

### RAG Policy Assistant

Policy documents were divided into overlapping chunks and stored in ChromaDB using MiniLM embeddings and cosine similarity.

The assistant retrieves relevant policy context and rejects questions when retrieval confidence is insufficient.

### Retention Copilot

The Copilot combines subscriber information, churn probabilities, customer segments and retrieved policy documents.

| Metric | Result |
|---|---:|
| Priority subscribers | 15 |
| Valid retention briefs | 15 |
| Validation success rate | 100% |

### Retention Policy Rules

| Risk condition | Recommended action |
|---|---|
| High risk and at least 3 failed recharges | Auto-renew setup call and grace extension |
| High risk and tenure of at least 12 months, otherwise | 15% loyalty discount |
| Other high-risk subscribers | Free add-on pack for 2 months |
| Medium or Low risk | No retention offer |

## Limitations and Next Steps

- The project uses synthetic subscriber data.
- Churn prediction is based on a single observation window.
- The language model is a deterministic offline mock.
- The retention priority list is based on historical test-set outcomes.
- Retrieval performance depends on chunk size and similarity threshold.

Future improvements include real-world data validation, continuous model monitoring and production-level LLM integration.