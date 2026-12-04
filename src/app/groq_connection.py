import os
import time

from dotenv import load_dotenv
from groq import Groq


def test_groq_connection():
    """Test the connection to the Groq API."""

    # Load environment variables from the project root .env file.
    load_dotenv()

    api_key = os.getenv("GROQ_API_KEY")
    model = os.getenv("GROQ_MODEL")

    # Validate configuration.
    if not api_key:
        raise ValueError("GROQ_API_KEY is missing from .env")

    if not model:
        raise ValueError("GROQ_MODEL is missing from .env")

    # Create Groq client.
    client = Groq(api_key=api_key)

    print(f"Connecting to Groq model: {model}")

    # Send one test request.
    start_time = time.perf_counter()

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": ("Reply with exactly one word: ACCOUNT"),
            }
        ],
    )

    latency = time.perf_counter() - start_time

    # Extract model response.
    answer = response.choices[0].message.content

    print("\nGroq connection successful!")
    print(f"Model: {response.model}")
    print(f"Response: {answer}")
    print(f"Latency: {latency:.3f} seconds")

    # Display token usage.
    if response.usage:
        print(f"Input tokens: {response.usage.prompt_tokens}")
        print(f"Output tokens: {response.usage.completion_tokens}")


if __name__ == "__main__":
    test_groq_connection()
