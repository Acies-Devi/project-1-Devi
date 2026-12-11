"""Few-shot customer support ticket classifier."""

import time

from fewshot.prompts import (
    build_system_prompt,
    build_user_prompt,
)
from zeroshot.prompt_definition import LABELS

from app.llm import complete

INVALID_LABEL = "__INVALID__"


def classify_ticket(
    ticket_text: str,
    examples,
) -> dict:
    """Classify a ticket using labelled few-shot examples."""

    system_prompt = build_system_prompt()

    user_prompt = build_user_prompt(
        ticket_text,
        examples,
    )

    start_time = time.perf_counter()

    response = complete(
        prompt=user_prompt,
        system_prompt=system_prompt,
    )

    latency = time.perf_counter() - start_time

    raw_response = str(response.get("text", "")).strip()

    # Strict validation, matching the zero-shot experiment.
    predicted_label = raw_response

    if predicted_label in LABELS:
        status = "valid"
    else:
        predicted_label = INVALID_LABEL
        status = "invalid"

    usage = response.get("usage", {})

    input_tokens = usage.get("prompt_tokens", 0)
    output_tokens = usage.get("completion_tokens", 0)

    return {
        "raw_response": raw_response,
        "predicted_label": predicted_label,
        "status": status,
        "latency_seconds": latency,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }
