import pandas as pd
import sqlite3
subscribers = pd.read_csv("data/clean/subscribers.csv")
recharges = pd.read_csv("data/clean/recharges.csv")
plans = pd.read_csv("data/clean/plans.csv")
conn = sqlite3.connect("data/tataplay.db")
subscribers.to_sql("subscribers", conn, if_exists="replace", index=False)
recharges.to_sql("recharges", conn, if_exists="replace", index=False)
plans.to_sql("plans", conn, if_exists="replace", index=False)
print(pd.read_sql_query(
    "SELECT name FROM sqlite_master WHERE type='table'",
    conn
))

conn.close()
