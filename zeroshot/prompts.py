"""Zero-shot classification prompts."""

from prompt_definition import CATEGORY_DEFINITIONS, LABELS


def build_system_prompt() -> str:
    """Build instructions for zero-shot ticket classification."""

    category_text = "\n".join(f"- {label}: {CATEGORY_DEFINITIONS[label]}" for label in LABELS)

    return f"""
You are an expert customer support ticket classifier.

Your task is to classify a customer support ticket
into exactly ONE of the following categories.

AVAILABLE CATEGORIES:
{category_text}

CLASSIFICATION RULES:
1. Read the complete customer ticket carefully.
2. Identify the customer's primary issue or request.
3. Select the most appropriate category.
4. Return exactly one category from the allowed list.
5. Do not return explanations or additional text.
6. Do not invent new categories.
7. Do not return multiple categories.

ALLOWED LABELS:
{", ".join(LABELS)}

Return only the category name in uppercase.
""".strip()


def build_user_prompt(ticket_text: str) -> str:
    """Build the user message for one customer ticket."""

    return f"""
Classify the following customer support ticket.

CUSTOMER TICKET:
{ticket_text}

Return exactly one category from the allowed labels.
""".strip()
