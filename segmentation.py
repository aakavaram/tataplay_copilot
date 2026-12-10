import pandas as pd
import numpy as np

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

subscribers = pd.read_csv("data/clean/subscribers.csv")

X = subscribers[[
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(X_scaled.shape)