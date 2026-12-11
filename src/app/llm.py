"""Reusable LLM connection using OpenRouter."""

import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

API_KEY = os.getenv("LLM_API_KEY")
MODEL = os.getenv("LLM_MODEL")

if not API_KEY:
    raise ValueError("LLM_API_KEY is missing from the .env file.")

if not MODEL:
    raise ValueError("LLM_MODEL is missing from the .env file.")

client = OpenAI(
    api_key=API_KEY,
    base_url="https://openrouter.ai/api/v1",
)


def complete(
    prompt: str,
    system_prompt: str = "You are a helpful assistant.",
) -> dict:
    """Send a prompt to OpenRouter and return response and usage."""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        temperature=0,
    )

    return {
        "text": response.choices[0].message.content or "",
        "usage": {
            "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
            "completion_tokens": (response.usage.completion_tokens if response.usage else 0),
        },
        "model": MODEL,
    }
