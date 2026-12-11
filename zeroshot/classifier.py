"""Zero-shot customer support ticket classifier."""

import time

from prompt_definition import LABELS
from prompts import (
    build_system_prompt,
    build_user_prompt,
)

from app.llm import complete

INVALID_LABEL = "__INVALID__"


def extract_text(response):
    """Extract generated text from the LLM response."""

    if isinstance(response, str):
        return response.strip()

    if isinstance(response, dict):
        return str(response.get("text") or response.get("content") or "").strip()

    return str(getattr(response, "text", None) or getattr(response, "content", None) or "").strip()


def extract_usage(response):
    """Extract token usage when available."""

    if isinstance(response, dict):
        usage = response.get("usage", {})
    else:
        usage = getattr(response, "usage", None)

    if usage is None:
        return 0, 0

    if isinstance(usage, dict):
        input_tokens = usage.get("prompt_tokens", 0)
        output_tokens = usage.get("completion_tokens", 0)
    else:
        input_tokens = getattr(usage, "prompt_tokens", 0)
        output_tokens = getattr(usage, "completion_tokens", 0)

    return input_tokens or 0, output_tokens or 0


def classify_ticket(ticket_text: str) -> dict:
    """
    Classify one customer support ticket using zero-shot prompting.

    No labelled training examples are provided.
    """

    system_prompt = build_system_prompt()
    user_prompt = build_user_prompt(ticket_text)

    prompt = f"{system_prompt}\n\n{user_prompt}"

    start_time = time.perf_counter()

    # Reuse the existing OpenRouter connection.
    response = complete(prompt)

    latency = time.perf_counter() - start_time

    raw_response = extract_text(response)

    # Strict validation: only exact allowed labels are valid.
    predicted_label = raw_response.strip()

    if predicted_label in LABELS:
        status = "valid"
    else:
        predicted_label = INVALID_LABEL
        status = "invalid"

    input_tokens, output_tokens = extract_usage(response)

    return {
        "raw_response": raw_response,
        "predicted_label": predicted_label,
        "status": status,
        "latency_seconds": latency,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }
