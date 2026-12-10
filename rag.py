
import re
import pandas as pd
import chromadb
import mock_llm

from pathlib import Path
from chromadb.utils import embedding_functions
from llm_client import call_llm

FALLBACK = "I don't have enough information to answer that."

client = chromadb.Client()
embedding = embedding_functions.ONNXMiniLM_L6_V2()

policies = {
    path.name: path.read_text(encoding="utf-8")
    for path in sorted(Path("data/policies").glob("*.txt"))
}


def chunk_text(text, size=400, overlap=60):
    """Split text into overlapping fixed character windows."""

    return [
        text[start:start + size]
        for start in range(0, len(text), size - overlap)
        if start + overlap < len(text)
    ]


def build_collection(size=400, overlap=60):
    """Build an in-memory cosine vector collection."""

    collection = client.create_collection(
        name=f"policies_{size}_{overlap}",
        embedding_function=embedding,
        metadata={"hnsw:space": "cosine"}
    )

    for source, content in policies.items():

        chunks = chunk_text(content, size, overlap)

        print(source, len(chunks))

        collection.add(
            ids=[f"{source}_{i}" for i in range(len(chunks))],
            documents=chunks,
            metadatas=[
                {"source": source, "chunk": i}
                for i in range(len(chunks))
            ]
        )

    print("Total chunks:", collection.count())

    return collection


collection = build_collection()


def retrieve(query, k=3, store=None):
    """Return the top matching chunks and cosine similarities."""

    if store is None:
        store = collection

    results = store.query(
        query_texts=[query],
        n_results=k
    )

    return [
        {
            "source": metadata["source"],
            "similarity": 1 - distance,
            "text": document
        }
        for metadata, distance, document in zip(
            results["metadatas"][0],
            results["distances"][0],
            results["documents"][0]
        )
    ]


def format_context(chunks):
    """Format retrieved chunks with their source filenames."""

    return "\n\n".join(
        f"[{chunk['source']}]\n{chunk['text']}"
        for chunk in chunks
    )


def words(text):
    """Return lower-case non-stopword tokens."""

    return set(re.findall(r"[a-z]+", text.lower())) - mock_llm.STOP


def keyword_search(question):
    """Return the policy sharing the largest number of keywords."""

    query_words = words(question)

    return max(
        sorted(policies),
        key=lambda name: len(query_words & words(policies[name]))
    )


evaluation = pd.read_csv("data/raw/policy_eval.csv").fillna("")

answerable = []
unanswerable = []

for _, row in evaluation.iterrows():

    score = retrieve(row["question"])[0]["similarity"]

    if row["expected_file"]:
        answerable.append(score)
    else:
        unanswerable.append(score)

THRESHOLD = (min(answerable) + max(unanswerable)) / 2

print("Answerable similarities:", answerable)
print("Unanswerable similarities:", unanswerable)
print("Threshold:", THRESHOLD)


def answer(question, store=None):
    """Answer only from retrieved policy context."""

    chunks = retrieve(question, store=store)

    if chunks[0]["similarity"] < THRESHOLD:
        return FALLBACK, []

    result = call_llm([
        {
            "role": "system",
            "content": (
                "POLICY ASSISTANT. Answer using only the context below. "
                "If there is insufficient information, say you do not "
                "have enough information."
            )
        },
        {
            "role": "user",
            "content": (
                "CONTEXT:\n" + format_context(chunks) +
                "\nQUESTION:\n" + question
            )
        }
    ])

    return result, [chunk["source"] for chunk in chunks]


if __name__ == "__main__":

    rows = []
    top1 = top3 = keyword_hits = 0

    for _, row in evaluation.iterrows():

        question = row["question"]
        expected = row["expected_file"]

        chunks = retrieve(question)
        sources = [c["source"] for c in chunks]

        grounded, _ = answer(question)

        ungrounded = call_llm([
            {
                "role": "system",
                "content": "POLICY ASSISTANT. Answer the question."
            },
            {"role": "user", "content": question}
        ])

        if expected:

            top1 += int(expected == sources[0])
            top3 += int(expected in sources)
            keyword_hits += int(keyword_search(question) == expected)

        rows.append({
            "question": question,
            "expected_file": expected,
            "top1_source": sources[0],
            "top1_similarity": chunks[0]["similarity"],
            "hit_at_3": bool(expected and expected in sources),
            "grounded_answer": grounded,
            "ungrounded_answer": ungrounded
        })

    pd.DataFrame(rows).to_csv("outputs/rag_eval.csv", index=False)

    print("Top-1 hits:", top1)
    print("Top-3 hits:", top3)
    print("Keyword hits:", keyword_hits)

    smaller = build_collection(size=200, overlap=30)

    print("\nSmaller chunk evaluation")

    for _, row in evaluation.iterrows():

        if row["expected_file"]:
            result, sources = answer(row["question"], smaller)

            print(row["question"])
            print(result)
            print(sources)
