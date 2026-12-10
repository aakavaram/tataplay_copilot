
import os
import time
import mock_llm

BASE_DELAY = 0.05
RECOVERED = 0


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Call the mock or configured live LLM with rate-limit retries."""

    global RECOVERED

    headers = {
        "Authorization": "Bearer mock-token",
        "Content-Type": "application/json"
    }

    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    post = mock_llm.post
    url = mock_llm.URL

    if os.getenv("LLM_MODE") == "live":
        import requests

        post = requests.post
        url = os.environ["LLM_URL"]
        headers["Authorization"] = (
            "Bearer " + os.environ["LLM_API_KEY"]
        )

    for attempt in range(4):

        response = post(url, headers=headers, json=payload)

        if response.status_code == 200:

            data = response.json()
            choice = data["choices"][0]

            if choice.get("finish_reason") == "length":
                print("Warning: response truncated")

            return choice["message"]["content"]

        if response.status_code == 429 and attempt < 3:
            RECOVERED += 1
            time.sleep(BASE_DELAY * 2 ** attempt)
            continue

        raise RuntimeError(
            f"LLM request failed: {response.status_code}"
        )


def langchain_call(prompt_value):
    """Convert LangChain messages into API messages."""

    role_map = {
        "system": "system",
        "human": "user",
        "ai": "assistant"
    }

    messages = [
        {
            "role": role_map[m.type],
            "content": m.content
        }
        for m in prompt_value.to_messages()
    ]

    return call_llm(messages)


if __name__ == "__main__":

    messages = [
        {"role": "user", "content": "What is my name?"}
    ]

    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "temperature": 0,
        "max_tokens": 300
    }

    mock_llm.reset()
    print("No authorization:", mock_llm.post(
        mock_llm.URL,
        headers={"Content-Type": "application/json"},
        json=payload
    ).status_code)

    mock_llm.reset()
    print("Wrong URL:", mock_llm.post(
        mock_llm.URL + "/wrong",
        headers={"Authorization": "Bearer mock-token",
                 "Content-Type": "application/json"},
        json=payload
    ).status_code)

    mock_llm.reset()
    print(call_llm(messages, max_tokens=3))

    mock_llm.reset()
    print(call_llm(messages))

    mock_llm.reset()
    print(call_llm([
        {"role": "user", "content": "My name is Asha."},
        {"role": "assistant", "content": "Hello Asha."},
        {"role": "user", "content": "What is my name?"}
    ]))

    mock_llm.reset()
    RECOVERED = 0

    for _ in range(30):
        call_llm(messages)

    print("Recovered rate limits:", RECOVERED)
    print("Total posts:", 30 + RECOVERED)
