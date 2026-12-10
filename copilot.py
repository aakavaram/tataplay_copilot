
import json
import sqlite3
import joblib
import pandas as pd
import numpy as np

from collections import Counter
from typing import Literal
from pydantic import BaseModel
from langchain_core.output_parsers import PydanticOutputParser

from rag import retrieve, format_context, policies
from ticket_extraction import parse_with_retry


model = joblib.load("outputs/churn_model.joblib")

priority = pd.read_csv("outputs/retention_priority.csv")
segments = pd.read_csv("outputs/segments.csv")

connection = sqlite3.connect("data/tataplay.db")


class RetentionBrief(BaseModel):

    subscriber_id: str

    risk_band: Literal["High", "Medium", "Low"]

    recommended_action: str

    policy_source: str


parser = PydanticOutputParser(pydantic_object=RetentionBrief)


def build_brief(subscriber_id):
    """Build a policy-grounded retention brief for a subscriber."""

    query = """
    SELECT s.*,

        COALESCE(SUM(
            CASE WHEN r.status = 'success' THEN 1 ELSE 0 END
        ), 0) AS n_success_6m,

        COALESCE(SUM(
            CASE WHEN r.status = 'failed' THEN 1 ELSE 0 END
        ), 0) AS n_failed_6m,

        CAST(
            julianday('2026-03-31') -
            julianday(MAX(
                CASE WHEN r.status = 'success'
                THEN r.recharge_date END
            )) AS INTEGER
        ) AS recency_days

    FROM subscribers s

    LEFT JOIN recharges r
        ON s.subscriber_id = r.subscriber_id
        AND date(r.recharge_date) <= '2026-03-31'

    WHERE s.subscriber_id = ?

    GROUP BY s.subscriber_id
    """

    row = pd.read_sql_query(
        query,
        connection,
        params=[subscriber_id]
    ).replace({None: np.nan})

    probability = float(priority.loc[
        priority["subscriber_id"] == subscriber_id,
        "churn_probability"
    ].iloc[0])

    model_features = list(model.feature_names_in_)

    rescored = model.predict_proba(row[model_features])[0, 1]

    assert round(probability, 4) == round(rescored, 4)

    risk_band = (
        "High" if probability >= 0.40
        else "Medium" if probability >= 0.20
        else "Low"
    )

    tenure = int(row["tenure_months"].iloc[0])
    failed = int(row["n_failed_6m"].iloc[0])

    segment = segments.loc[
        segments["subscriber_id"] == subscriber_id,
        "segment_name"
    ].iloc[0]

    chunks = retrieve(
        f"retention offer for a {risk_band} risk subscriber "
        f"with {tenure} months tenure and {failed} failed recharges"
    )

    facts = {
        "subscriber_id": subscriber_id,
        "risk_band": risk_band,
        "tenure_months": tenure,
        "failed_recharges_6m": failed,
        "segment": segment
    }

    facts_text = "\n".join(
        f"{key}: {value}"
        for key, value in facts.items()
    )

    messages = [
        {
            "role": "system",
            "content": (
                "RETENTION BRIEF. Reply with one JSON object only. "
                "Use only the policy context. "
                + parser.get_format_instructions()
            )
        },
        {
            "role": "user",
            "content": (
                "FACTS:\n" + facts_text +
                "\n\nPOLICY CONTEXT:\n" +
                format_context(chunks)
            )
        }
    ]

    def consistency(record):
        """Check that the generated brief matches subscriber facts."""

        if record.subscriber_id != subscriber_id:
            raise ValueError("Subscriber ID mismatch")

        if record.risk_band != risk_band:
            raise ValueError("Risk band mismatch")

        if record.policy_source not in policies:
            raise ValueError("Invalid policy source")

        if record.policy_source != "retention_offers_policy.txt":
            raise ValueError("Incorrect retention policy")

    record, attempts, error = parse_with_retry(
        messages, parser, consistency
    )

    return {
        "facts": facts,
        "churn_probability": probability,
        "status": "valid" if record else "manual_review",
        "brief": record.model_dump() if record else None
    }


if __name__ == "__main__":

    risk_counts = Counter()
    action_counts = Counter()
    valid = 0

    with open(
        "outputs/retention_briefs.jsonl",
        "w",
        encoding="utf-8"
    ) as file:

        for subscriber_id in priority["subscriber_id"]:

            result = build_brief(subscriber_id)

            file.write(json.dumps(result) + "\n")

            if result["brief"]:
                valid += 1

                risk_counts[result["brief"]["risk_band"]] += 1

                action_counts[
                    result["brief"]["recommended_action"]
                ] += 1

    print("Valid briefs:", valid)
    print("Risk counts:", risk_counts)
    print("Recommended actions:", action_counts)

    connection.close()
