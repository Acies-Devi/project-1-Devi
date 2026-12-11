"""Build prompts for few-shot ticket classification."""

from zeroshot.prompt_definition import (
    CATEGORY_DEFINITIONS,
    LABELS,
)


def build_system_prompt() -> str:
    """Build the system instructions."""

    categories = "\n".join(f"- {label}: {CATEGORY_DEFINITIONS[label]}" for label in LABELS)

    return f"""
You are an expert customer support ticket classifier.

Your task is to classify customer support tickets into exactly
one of the following categories:

{categories}

Instructions:

1. Carefully understand the customer ticket.
2. Use the category definitions.
3. Learn from the labelled examples provided.
4. Select exactly one category.
5. Do not create new categories.
6. Return only the category name in uppercase.
7. Do not provide explanations.
""".strip()


def build_user_prompt(ticket_text: str, examples) -> str:
    """Build the user prompt with labelled examples."""

    example_sections = []

    for index, example in enumerate(
        examples.itertuples(index=False),
        start=1,
    ):
        example_sections.append(
            f"Example {index}\nTicket: {example.text}\nCategory: {example.label}"
        )

    examples_text = "\n\n".join(example_sections)

    return f"""
Here are labelled examples of customer support tickets:

{examples_text}

Now classify the following new ticket.

Customer ticket:
{ticket_text}

Return only one category from the allowed categories.
""".strip()
