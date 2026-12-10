import pandas as pd
import sqlite3

conn = sqlite3.connect("data/tataplay.db")

with open("sql/queries.sql", "r") as f:
    queries = f.read().split(";")

for i, query in enumerate(queries, start=1):
    if query.strip():
        result = pd.read_sql_query(query, conn)

        print(f"\n========== Q{i} ==========")
        print(result)

        if i == 2:
            print("Total subscribers:", len(result))
            print("Zero tenure:",
                  (result["tenure_months"] == 0).sum())

        if i == 3:
            print("\nRank 1 count by city:")
            print(result[result["city_rank"] == 1]
                  .groupby("city").size())

            print("\nRow number 1 count by city:")
            print(result[result["row_num"] == 1]
                  .groupby("city").size())

            print("\nKolkata first four rows:")
            print(result[result["city"] == "Kolkata"].head(4))

        if i == 4:
            print("Total rows:", len(result))
            print("Final running total:",
                  result["running_total"].iloc[-1])
            subscribers = pd.read_csv("data/clean/subscribers.csv")
recharges = pd.read_csv("data/clean/recharges.csv")
plans = pd.read_csv("data/clean/plans.csv")

merged = recharges.merge(subscribers, on="subscriber_id")
merged = merged.merge(plans, on="plan_id")

success = merged[merged["status"] == "success"]

revenue = success.groupby("plan_name")["amount_inr"].sum()

print("Premium revenue:", revenue.loc["Premium"])

conn.close()