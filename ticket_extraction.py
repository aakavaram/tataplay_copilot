
import json
import pandas as pd
import mock_llm
import llm_client

from collections import Counter
from typing import Literal, Optional
from pydantic import BaseModel, Field, ValidationError
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser


class TicketRecord(BaseModel):

    subscriber_id: Optional[str] = None

    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other"
    ]

    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


parser = PydanticOutputParser(pydantic_object=TicketRecord)

prompt = ChatPromptTemplate.from_messages([
    ("system", "TICKET EXTRACTOR. Extract the ticket details.\n{instructions}"),
    ("human", "{ticket}")
]).partial(instructions=parser.get_format_instructions())


def parse_with_retry(messages, parser, consistency=None):
    """Validate an LLM reply and retry invalid outputs twice."""

    messages = list(messages)
    first_error = None

    for attempt in range(1, 4):

        reply = llm_client.call_llm(messages)

        try:
            record = parser.parse(reply)

            if consistency is not None:
                consistency(record)

            return record, attempt, first_error

        except (ValueError, Exception) as error:

            if first_error is None:
                try:
                    json.loads(reply)
                    first_error = "schema_error"
                except json.JSONDecodeError:
                    first_error = "invalid_json"

            messages.extend([
                {"role": "assistant", "content": reply},
                {
                    "role": "user",
                    "content": "VALIDATION ERROR: " + str(error)
                }
            ])

    return None, 3, first_error


if __name__ == "__main__":

    for category, urgency in [
        ("billing", "3"),
        ("billing", 9),
        ("refund", 3)
    ]:
        try:
            record = TicketRecord(
                category=category,
                urgency=urgency,
                wants_refund=False
            )
            print(record)

        except ValidationError as error:
            for item in error.errors():
                print(item["loc"], item["type"])

    tickets = pd.read_csv("data/raw/tickets.csv")

    mock_llm.reset()
    llm_client.RECOVERED = 0

    counts = Counter()
    errors = Counter()

    refunds = 0
    null_ids = 0

    with open(
        "outputs/ticket_extractions.jsonl",
        "w",
        encoding="utf-8"
    ) as file:

        for _, row in tickets.iterrows():

            formatted = prompt.invoke({"ticket": row["text"]})

            messages = [
                {
                    "role": "system" if m.type == "system" else "user",
                    "content": m.content
                }
                for m in formatted.to_messages()
            ]

            record, attempts, error = parse_with_retry(
                messages, parser
            )

            if error:
                errors[error] += 1

            if record is not None:
                status = "valid"

                counts[f"valid_attempt_{attempts}"] += 1
                refunds += int(record.wants_refund)
                null_ids += int(record.subscriber_id is None)

            else:
                status = "manual_review"
                counts[status] += 1

            result = {
                "ticket_id": row["ticket_id"],
                "status": status,
                "attempts": attempts,
                "record": record.model_dump() if record else None
            }

            file.write(json.dumps(result) + "\n")

    print("Outcomes:", counts)
    print("First attempt errors:", errors)
    print("Refund requests:", refunds)
    print("Null subscriber IDs:", null_ids)
    print("Rate limits:", llm_client.RECOVERED)
