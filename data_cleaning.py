import pandas as pd
import numpy as np
subscribers = pd.read_csv("data/raw/subscribers.csv")
recharges = pd.read_csv("data/raw/recharges.csv")
subscribers = (subscribers.drop_duplicates())
print(subscribers.shape)
subscribers["city"] = subscribers["city"].str.strip()
subscribers["city"] = subscribers["city"].str.lower()
city_mapping = {
    "bangalore": "bengaluru",
    "bombay": "mumbai",
    "madras": "chennai",
    "calcutta": "kolkata",
    "new delhi": "delhi",
    "hyd": "hyderabad"
}
subscribers["city"].replace(city_mapping)
print(subscribers["city"].head())
print(subscribers["city"].unique())
print(subscribers["city"].value_counts())
subscribers["city"] = subscribers["city"].replace(city_mapping)
subscribers["city"] = subscribers["city"].str.title()
print(subscribers["city"].value_counts())
subscribers["auto_renew"] = subscribers["auto_renew"].str.lower()
auto_renew_mapping = {
    "yes": "Yes",
    "y": "Yes", "no": "No","n":"No"
}
subscribers["auto_renew"] = subscribers["auto_renew"].replace(auto_renew_mapping)
print(subscribers["auto_renew"].value_counts())
invalid_age = ((subscribers["age"] < 10) | (subscribers["age"] > 100))
subscribers.loc[invalid_age, "age"] = np.nan
missing = subscribers["age"].isnull().sum()
print(missing)
missing = subscribers["payment_mode"].isnull().sum()
print(missing)
print(subscribers["churned"].sum())
churned_count = subscribers["churned"].sum()
total_subscribers = len(subscribers)
churn_rate = (churned_count / total_subscribers) * 100
print(round(churn_rate, 2))
recharges = (recharges.drop_duplicates())
print(recharges.shape)
valid_ids = recharges["subscriber_id"].isin(subscribers["subscriber_id"])
recharges = recharges[valid_ids]
print(recharges.shape)
recharges["status"] = recharges["status"].str.lower()
print(recharges["status"].value_counts())
conversion = pd.to_numeric(recharges["amount_inr"], errors="coerce")
missing = conversion.isnull().sum()
print(missing)
recharges = pd.merge(
    recharges,
    subscribers[["subscriber_id", "monthly_recharge_inr"]],
    on="subscriber_id",
    how="left"
)
print(recharges.shape)
print(recharges.head())
recharges["amount_inr"] = pd.to_numeric(recharges["amount_inr"], errors="coerce")
invalid_amount = recharges["amount_inr"].isnull()
recharges.loc[invalid_amount, "amount_inr"] = recharges.loc[invalid_amount, "monthly_recharge_inr"]
missing = recharges["amount_inr"].isnull().sum()
print(missing)
print(recharges["amount_inr"].dtype)
recharges = recharges.drop(columns=["monthly_recharge_inr"])
print(recharges.shape)
recharges["recharge_date"] = pd.to_datetime(recharges["recharge_date"], errors="coerce")
print(recharges["recharge_date"].dtype)
successful = recharges[recharges["status"] == "success"]
print(successful["amount_inr"].sum())
import os
os.makedirs("data/clean", exist_ok=True)
plans = pd.read_csv("data/raw/plans.csv")
subscribers.to_csv("data/clean/subscribers.csv", index=False)
recharges.to_csv("data/clean/recharges.csv", index=False)
plans.to_csv("data/clean/plans.csv", index=False)