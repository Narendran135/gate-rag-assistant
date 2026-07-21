"""Chat client backed by a local Ollama server."""

from ollama import Client

import config

_client = Client(host=config.OLLAMA_HOST)


def generate(system_prompt, user_prompt, model=None):
    """Send a single-turn chat request and return the assistant's message text."""
    response = _client.chat(
        model=model or config.LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        options={"temperature": 0.1},
    )
    return response["message"]["content"].strip()
