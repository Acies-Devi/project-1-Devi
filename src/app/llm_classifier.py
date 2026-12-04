import os
import time

from dotenv import load_dotenv
from groq import Groq
from src.app.llm_prompt import build_few_shot_messages, build_zero_shot_messages, parse_label


def create_groq_client() -> tuple[Groq, str]:
    """Create the Groq client using environment variables."""

    load_dotenv()

    api_key = os.getenv("GROQ_API_KEY")
    model = os.getenv("GROQ_MODEL")

    if not api_key:
        raise ValueError("GROQ_API_KEY is missing from .env")

    if not model:
        raise ValueError("GROQ_MODEL is missing from .env")

    return Groq(api_key=api_key), model


def classify_zero_shot(
    ticket_text: str,
    client: Groq,
    model: str,
) -> dict:
    """Classify one ticket using the zero-shot LLM approach."""

    messages = build_zero_shot_messages(ticket_text)

    start_time = time.perf_counter()

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0,
    )

    latency = time.perf_counter() - start_time

    raw_response = response.choices[0].message.content
    prediction = parse_label(raw_response)

    usage = response.usage

    input_tokens = usage.prompt_tokens if usage else 0
    output_tokens = usage.completion_tokens if usage else 0

    return {
        "raw_response": raw_response,
        "prediction": prediction,
        "is_valid": prediction != "__INVALID__",
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "latency_seconds": latency,
    }


def classify_few_shot(
    ticket_text: str,
    examples: list[dict[str, str]],
    client: Groq,
    model: str,
) -> dict:
    """Classify one ticket using few-shot prompting."""

    messages = build_few_shot_messages(
        ticket_text=ticket_text,
        examples=examples,
    )

    start_time = time.perf_counter()

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0,
    )

    latency = time.perf_counter() - start_time

    raw_response = response.choices[0].message.content

    prediction = parse_label(raw_response)

    usage = response.usage

    input_tokens = usage.prompt_tokens if usage else 0
    output_tokens = usage.completion_tokens if usage else 0

    return {
        "raw_response": raw_response,
        "prediction": prediction,
        "is_valid": prediction != "__INVALID__",
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "latency_seconds": latency,
    }
