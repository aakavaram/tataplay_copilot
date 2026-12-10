
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

Path("outputs").mkdir(exist_ok=True)

subscribers = pd.read_csv("data/clean/subscribers.csv")

# Task 1: K-means clustering

cluster_features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

scaler = StandardScaler()
X_cluster = scaler.fit_transform(subscribers[cluster_features])

results = []

for k in range(2, 9):
    model = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = model.fit_predict(X_cluster)

    results.append({
        "K": k,
        "inertia": model.inertia_,
        "silhouette": silhouette_score(X_cluster, labels)
    })

print("\nK-Means Results")
print(pd.DataFrame(results).round(3).to_string(index=False))

# Task 2: Segment profiles

kmeans = KMeans(n_clusters=4, n_init=10, random_state=42)

subscribers["segment_id"] = kmeans.fit_predict(X_cluster)

profile = subscribers.groupby("segment_id").agg(
    size=("subscriber_id", "count"),
    mean_tenure=("tenure_months", "mean"),
    weekly_hours=("hours_watched_per_week", "mean"),
    monthly_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean")
)

premium = profile["monthly_recharge"].idxmax()
at_risk = profile["churn_rate"].idxmax()

segment_names = {
    premium: "Premium",
    at_risk: "At-Risk"
}

remaining = profile.drop(index=list(segment_names))
remaining = remaining.sort_values("mean_tenure")

other_names = ["Regular", "Loyal"]

for segment_id, name in zip(remaining.index, other_names):
    segment_names[segment_id] = name

subscribers["segment_name"] = subscribers["segment_id"].map(segment_names)

profile["segment_name"] = profile.index.map(segment_names)

print("\nSegment Profiles")
print(profile.round(3))

subscribers[
    ["subscriber_id", "segment_id", "segment_name"]
].to_csv("outputs/segments.csv", index=False)

# New subscriber assignment

new_subscriber = pd.DataFrame(
    [[4, 15, 520]],
    columns=cluster_features
)

scaled_new = scaler.transform(new_subscriber)

distances = np.linalg.norm(
    kmeans.cluster_centers_ - scaled_new[0],
    axis=1
)

nearest = np.argmin(distances)
prediction = kmeans.predict(scaled_new)[0]

print("\nCentroid distances:", distances)
print("Manual assignment:", segment_names[nearest])
print("Model assignment:", segment_names[prediction])

assert nearest == prediction

# Task 3: Correlation

correlation_features = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

corr = subscribers[correlation_features].corr()

print("\nCorrelation Matrix")
print(corr.round(3))

print("\nCorrelation above 0.9")

for i in range(len(correlation_features)):
    for j in range(i + 1, len(correlation_features)):
        value = corr.iloc[i, j]

        if abs(value) > 0.9:
            print(
                correlation_features[i],
                correlation_features[j],
                round(value, 3)
            )

# Regression

active = subscribers[subscribers["churned"] == 0].copy()

features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

X = active[features]
y = active["next_cycle_recharge_inr"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nRegression split:", X_train.shape, X_test.shape)

alphas = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

models = {
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(),
    "Lasso": Lasso(max_iter=10000)
}

trained_models = {}
regression_results = []

for name, model in models.items():

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", model)
    ])

    if name == "Linear Regression":
        cv_score = cross_val_score(
            pipeline, X_train, y_train,
            cv=5, scoring="r2"
        ).mean()

        pipeline.fit(X_train, y_train)
        best_model = pipeline
        best_alpha = None

    else:
        grid = GridSearchCV(
            pipeline,
            {"model__alpha": alphas},
            cv=5,
            scoring="r2"
        )

        grid.fit(X_train, y_train)

        best_model = grid.best_estimator_
        best_alpha = grid.best_params_["model__alpha"]
        cv_score = grid.best_score_

    predictions = best_model.predict(X_test)

    trained_models[name] = best_model

    regression_results.append({
        "Model": name,
        "Alpha": best_alpha,
        "CV_R2": cv_score,
        "Test_R2": r2_score(y_test, predictions),
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_test, predictions))
    })

print("\nRegression Results")
print(pd.DataFrame(regression_results).round(4).to_string(index=False))

lasso_coefficients = trained_models["Lasso"].named_steps["model"].coef_

print("\nLasso Zero Coefficients")

for feature, coefficient in zip(features, lasso_coefficients):
    if coefficient == 0:
        print(feature)

# Stability experiment

linear_coefficients = []
ridge_coefficients = []

feature_index = features.index("hours_watched_per_week")

for k in range(5):

    sample_X = X_train.sample(frac=0.8, random_state=k)
    sample_y = y_train.loc[sample_X.index]

    linear = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    ridge = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=30))
    ])

    linear.fit(sample_X, sample_y)
    ridge.fit(sample_X, sample_y)

    linear_coefficients.append(
        linear.named_steps["model"].coef_[feature_index]
    )

    ridge_coefficients.append(
        ridge.named_steps["model"].coef_[feature_index]
    )

print("\nCoefficient Stability")
print("Linear Regression SD:", np.std(linear_coefficients))
print("Ridge SD:", np.std(ridge_coefficients))

# Task 4: Revenue at Risk

scores = pd.read_csv("outputs/test_scores.csv")

test_subscribers = scores.merge(
    subscribers.drop(columns=["churned"]),
    on="subscriber_id",
    validate="one_to_one"
)

test_subscribers["predicted_next_recharge_inr"] = (
    trained_models["Ridge"].predict(test_subscribers[features])
)

test_subscribers["revenue_at_risk_inr"] = (
    test_subscribers["churn_probability"] *
    test_subscribers["predicted_next_recharge_inr"]
)

priority = test_subscribers.nlargest(15, "revenue_at_risk_inr")

priority = priority[[
    "subscriber_id",
    "churn_probability",
    "predicted_next_recharge_inr",
    "revenue_at_risk_inr",
    "segment_name",
    "churned"
]]

priority.to_csv("outputs/retention_priority.csv", index=False)

print("\nRetention Priority")
print(priority.to_string(index=False))

print("Total Revenue at Risk:", priority["revenue_at_risk_inr"].sum())
print("Actual Churners:", priority["churned"].sum())
print("Part C Completed")
