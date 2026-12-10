import pandas as pd

subscribers = pd.read_csv("data/clean/subscribers.csv")
recharges = pd.read_csv("data/clean/recharges.csv")
plans = pd.read_csv("data/clean/plans.csv")
merged = pd.merge(subscribers, recharges, on="subscriber_id", how="inner")
merged = pd.merge(merged, plans, on="plan_id", how="inner")
successful = merged[merged["status"] == "success"]
revenue = successful.groupby("plan_name")["amount_inr"].sum()
print(revenue)