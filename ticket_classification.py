
import pandas as pd
import mock_llm
import llm_client

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

tickets = pd.read_csv("data/raw/tickets.csv")
examples = pd.read_csv("data/raw/few_shot_examples.csv")

tickets = tickets[tickets["text"].str.strip() != "..."].copy()

labels = ["billing", "signal", "plan_change", "cancellation"]

weak = "TICKET CLASSIFIER. Classify the ticket."

strong = (
    "TICKET CLASSIFIER. You are a customer support specialist. "
    "Classify the ticket into exactly one of these labels: "
    "billing, signal, plan_change, cancellation. "
    "Respond with only the label. Do not create new labels."
)

example_text = []

for _, row in examples.iterrows():
    example_text.append(
        f"Ticket: {row['text']}\nLabel: {row['label']}"
    )

few_shot = strong + "\n\nExamples:\n" + "\n\n".join(example_text)

prompts = {
    "weak": weak,
    "zero_shot": strong,
    "few_shot": few_shot
}

for name, system_prompt in prompts.items():

    mock_llm.reset()
    llm_client.RECOVERED = 0

    prompt = ChatPromptTemplate.from_messages([
        ("system", "{system_prompt}"),
        ("human", "{ticket}")
    ]).partial(system_prompt=system_prompt)

    chain = prompt | llm_client.langchain_call | StrOutputParser()

    tickets[name] = tickets["text"].apply(
        lambda ticket: chain.invoke(
            {"ticket": ticket}
        ).strip().lower()
    )

    valid = tickets[name].isin(labels).sum()
    correct = (tickets[name] == tickets["true_category"]).sum()

    print(name)
    print("Valid:", valid)
    print("Correct:", correct)
    print("Accuracy:", correct / len(tickets))
    print("Rate limits:", llm_client.RECOVERED)

tickets[[
    "ticket_id",
    "true_category",
    "zero_shot",
    "few_shot"
]].to_csv("outputs/ticket_classification.csv", index=False)

print("\nFew-shot errors")

print(tickets.loc[
    tickets["few_shot"] != tickets["true_category"],
    ["ticket_id", "text", "true_category", "few_shot"]
].to_string(index=False))
