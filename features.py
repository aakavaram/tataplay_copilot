import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
subscribers = pd.read_csv("data/clean/subscribers.csv")
recharges = pd.read_csv("data/clean/recharges.csv")
recharges["recharge_date"] = pd.to_datetime(recharges["recharge_date"])

# Successful recharge count
success = recharges[recharges["status"] == "success"]
n_success_6m = success.groupby("subscriber_id").size()

# Failed recharge count
failed = recharges[recharges["status"] == "failed"]
n_failed_6m = failed.groupby("subscriber_id").size()

print(n_success_6m)
print(n_failed_6m)
last_success = success.groupby("subscriber_id")["recharge_date"].max()

reference_date = pd.Timestamp("2026-03-31")

recency_days = (reference_date - last_success).dt.days
subscribers = subscribers.join(
    n_success_6m.rename("n_success_6m"),
    on="subscriber_id"
)
subscribers = subscribers.join(
    n_failed_6m.rename("n_failed_6m"),
    on="subscriber_id"
)
subscribers = subscribers.join(
    recency_days.rename("recency_days"),
    on="subscriber_id"
)
subscribers["n_success_6m"] = subscribers["n_success_6m"].fillna(0)

subscribers["n_failed_6m"] = subscribers["n_failed_6m"].fillna(0)
print(subscribers.shape)
print(subscribers["recency_days"].isnull().sum())
X = subscribers.drop(columns=[
    "subscriber_id",
    "next_cycle_recharge_inr",
    "closure_request_logged",
    "churned"
])

y = subscribers["churned"]
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train,
    test_size=0.25,
    random_state=42,
    stratify=y_train
)
print(X_train.shape)
print(X_val.shape)
print(X_test.shape)
print(y_train.sum())
print(y_val.sum())
print(y_test.sum())
imputer = SimpleImputer(strategy="median")
imputer.fit_transform(X_train[["age"]])
X_test[["age"]] = imputer.transform(X_test[["age"]])
imputer_cat = SimpleImputer(strategy="most_frequent")
X_train[["payment_mode"]] = imputer_cat.fit_transform(X_train[["payment_mode"]])
X_test[["payment_mode"]] = imputer_cat.transform(X_test[["payment_mode"]])
encoder = OneHotEncoder(handle_unknown="ignore")
encoded_train = encoder.fit_transform(X_train[["payment_mode"]])
encoded_test = encoder.transform(X_test[["payment_mode"]])
print(encoded_train.shape)
print(encoder.get_feature_names_out())
print(X_train.dtypes)
cat_cols = ["city", "plan_id", "payment_mode", "auto_renew"]
encoded_train = encoder.fit_transform(X_train[cat_cols])
encoded_test = encoder.transform(X_test[cat_cols])
print(encoded_train.shape)
print(encoded_test.shape)
print(encoder.get_feature_names_out())
num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehotencoder", OneHotEncoder(handle_unknown="ignore"))
])
num_cols = X_train.drop(columns=cat_cols).columns.tolist()
print(num_cols)
print(len(num_cols))
preprocessor = ColumnTransformer([
    ("num", num_pipeline, num_cols),
    ("cat", cat_pipeline, cat_cols)
])
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression())
])
model.fit(X_train, y_train)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("precision_score:", precision_score(y_test, y_pred))
print(" recall_score:",  recall_score(y_test, y_pred))
print(" f1_score:",  f1_score(y_test, y_pred))
print("confusion_matrix:", confusion_matrix(y_test, y_pred))
rf_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(random_state=42))])
rf_model.fit(X_train, y_train)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
y_pred = rf_model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("precision_score:", precision_score(y_test, y_pred))
print(" recall_score:",  recall_score(y_test, y_pred))
print(" f1_score:",  f1_score(y_test, y_pred))
print("confusion_matrix:", confusion_matrix(y_test, y_pred))
baseline = DummyClassifier(strategy="most_frequent")
dt_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", DecisionTreeClassifier(random_state=42))])
dt_model.fit(X_train, y_train)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
y_pred = dt_model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("precision_score:", precision_score(y_test, y_pred))
print(" recall_score:",  recall_score(y_test, y_pred))
print(" f1_score:",  f1_score(y_test, y_pred))
print("confusion_matrix:", confusion_matrix(y_test, y_pred))
print("Training Accuracy:", dt_model.score(X_train, y_train))
for depth in range(1, 11):
    dt_model.fit(X_train, y_train)
    train_acc = dt_model.score(X_train, y_train)
    y_pred = dt_model.predict(X_val)
    val_f1 = f1_score(y_val, y_pred)
    print(depth, train_acc, val_f1)
    dt_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier",DecisionTreeClassifier(max_depth=depth, random_state=42))])
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
import numpy as np
import pandas as pd

baseline = np.zeros(len(y_val), dtype=int)

print("Baseline Accuracy:", accuracy_score(y_val, baseline))
print("Baseline F1:", f1_score(y_val, baseline))

rf_model = Pipeline([
    ("preprocessor", clone(preprocessor)),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

rf_model.fit(X_train, y_train)

print("RF Training Accuracy:", rf_model.score(X_train, y_train))
print("RF Validation F1:", f1_score(y_val, rf_model.predict(X_val)))
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

lr_pipeline = Pipeline([
    ("preprocessor", clone(preprocessor)),
    ("classifier", LogisticRegression(max_iter=1000))
])

lr_params = {
    "classifier__C": [0.01, 0.1, 1, 10, 100]
}

lr_grid = GridSearchCV(
    lr_pipeline,
    lr_params,
    cv=cv,
    scoring="f1",
    n_jobs=-1
)

lr_grid.fit(X_train, y_train)

print("Best Parameters:", lr_grid.best_params_)
print("Best CV F1:", lr_grid.best_score_)
print("Standard Deviation:",
      lr_grid.cv_results_["std_test_score"][lr_grid.best_index_])
rf_params = {
    "classifier__n_estimators": [50, 100, 150],
    "classifier__max_depth": [3, 4, 5, 6, 8],
    "classifier__max_features": [3, 4, 5]
}

rf_grid = GridSearchCV(
    clone(rf_model),
    rf_params,
    cv=cv,
    scoring="f1",
    n_jobs=-1
)

rf_grid.fit(X_train, y_train)

print("Best Parameters:", rf_grid.best_params_)
print("Best CV F1:", rf_grid.best_score_)
print("Standard Deviation:",
      rf_grid.cv_results_["std_test_score"][rf_grid.best_index_])

print("Parameter Combinations:", 3 * 5 * 3)
print("Cross-validation Model Fits:", 45 * 5)
from sklearn.metrics import confusion_matrix
from sklearn.metrics import precision_score, recall_score

best_lr = lr_grid.best_estimator_
best_rf = rf_grid.best_estimator_

models = {
    "Logistic Regression": best_lr,
    "Random Forest": best_rf
}

thresholds = np.round(np.arange(0.10, 0.91, 0.05), 2)

best_thresholds = {}
validation_costs = {}

for name, model in models.items():

    probabilities = model.predict_proba(X_val)[:, 1]

    results = []

    for threshold in thresholds:

        predictions = (probabilities >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_val, predictions, labels=[0, 1]
        ).ravel()

        cost = (1200 * fn) + (300 * fp)

        results.append({
            "threshold": threshold,
            "cost": cost
        })

    cost_table = pd.DataFrame(results)

    best_row = cost_table.loc[cost_table["cost"].idxmin()]

    best_thresholds[name] = best_row["threshold"]
    validation_costs[name] = best_row["cost"]

    print("\n", name)
    print(cost_table)
    print("Best Threshold:", best_thresholds[name])
    print("Minimum Validation Cost:", validation_costs[name])
    selected_name = min(validation_costs, key=validation_costs.get)

selected_model = models[selected_name]
selected_threshold = best_thresholds[selected_name]

print("Selected Model:", selected_name)
print("Selected Threshold:", selected_threshold)
print("Validation Cost:", validation_costs[selected_name])
for name, model in models.items():

    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (
        probabilities >= best_thresholds[name]
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    cost = (1200 * fn) + (300 * fp)

    print("\nModel:", name)
    print("TN:", tn)
    print("FP:", fp)
    print("FN:", fn)
    print("TP:", tp)

    print("Precision:", precision_score(y_test, predictions))
    print("Recall:", recall_score(y_test, predictions))
    print("F1:", f1_score(y_test, predictions))
    print("Total Cost:", cost)

no_action_cost = 1200 * (y_test == 1).sum()
offer_everybody_cost = 300 * (y_test == 0).sum()

print("\nNo Action Cost:", no_action_cost)
print("Offer Everybody Cost:", offer_everybody_cost)
feature_names = best_rf.named_steps[
    "preprocessor"
].get_feature_names_out()

importances = best_rf.named_steps[
    "classifier"
].feature_importances_

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
})

importance_df = importance_df.sort_values(
    "importance", ascending=False
)

print(importance_df.head(5))
import joblib
import os

os.makedirs("outputs", exist_ok=True)

joblib.dump(
    selected_model,
    "outputs/churn_model.joblib"
)

loaded_model = joblib.load(
    "outputs/churn_model.joblib"
)

original_predictions = (
    selected_model.predict_proba(X_test)[:, 1]
    >= selected_threshold
).astype(int)

loaded_predictions = (
    loaded_model.predict_proba(X_test)[:, 1]
    >= selected_threshold
).astype(int)

print("Predictions Match:",
      np.array_equal(original_predictions, loaded_predictions))
test_subscribers = subscribers.loc[X_test.index]

assert np.array_equal(
    test_subscribers["churned"].to_numpy(),
    y_test.to_numpy()
)

test_scores = pd.DataFrame({
    "subscriber_id": test_subscribers["subscriber_id"].to_numpy(),
    "churn_probability": selected_model.predict_proba(X_test)[:, 1],
    "churned": y_test.to_numpy()
})

test_scores.to_csv(
    "outputs/test_scores.csv",
    index=False
)

print(test_scores.head())
print(test_scores.shape)
lr_features = best_lr.named_steps[
    "preprocessor"
].get_feature_names_out()

coefficients = best_lr.named_steps[
    "classifier"
].coef_[0]

coef_df = pd.DataFrame({
    "feature": lr_features,
    "coefficient": coefficients
})

print("\nLogistic Regression Coefficients:")

for feature in [
    "support_calls_90d",
    "tenure_months",
    "n_failed_6m"
]:
    print(
        coef_df[coef_df["feature"].str.endswith(feature)]
        .to_string(index=False)
    )

print("\nOutput Files:")

print("Model saved:",
      os.path.exists("outputs/churn_model.joblib"))

print("CSV saved:",
      os.path.exists("outputs/test_scores.csv"))

print("Train:", X_train.shape, y_train.sum())
print("Validation:", X_val.shape, y_val.sum())
print("Test:", X_test.shape, y_test.sum())
prep = clone(preprocessor)
prep.fit(X_train)

transformed = prep.transform(X_train)

print("Output columns:", transformed.shape[1])

num_pipe = prep.named_transformers_["num"]

num_columns = list(
    next(cols for name, trans, cols in prep.transformers_
         if name == "num")
)

print("Median Age:",
      num_pipe.steps[0][1].statistics_[
          num_columns.index("age")
      ])

print("Scaler Tenure Mean:",
      num_pipe.steps[1][1].mean_[
          num_columns.index("tenure_months")
      ])

print("Full Data Tenure Mean:",
      subscribers["tenure_months"].mean())

if hasattr(transformed, "toarray"):
    transformed = transformed.toarray()

print("Missing Values:", np.isnan(transformed).sum())
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

clean_subscribers = pd.read_csv(
    "data/clean/subscribers.csv"
).set_index("subscriber_id")

leak_cols = [
    "closure_request_logged",
    "next_cycle_recharge_inr"
]

X_train_leak = X_train.copy()
X_val_leak = X_val.copy()

for col in leak_cols:
    X_train_leak[col] = subscribers.loc[
        X_train.index, "subscriber_id"
    ].map(clean_subscribers[col])

    X_val_leak[col] = subscribers.loc[
        X_val.index, "subscriber_id"
    ].map(clean_subscribers[col])

leak_num = num_columns + ["next_cycle_recharge_inr"]

leak_cat = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
    "closure_request_logged"
]

leak_preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), leak_num),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), leak_cat)
])

leak_model = Pipeline([
    ("preprocessor", leak_preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

leak_model.fit(X_train_leak, y_train)

leak_pred = leak_model.predict(X_val_leak)
safe_pred = rf_model.predict(X_val)

print("With Leakage Accuracy:",
      accuracy_score(y_val, leak_pred))

print("With Leakage F1:",
      f1_score(y_val, leak_pred))

print("Without Leakage Accuracy:",
      accuracy_score(y_val, safe_pred))

print("Without Leakage F1:",
      f1_score(y_val, safe_pred))