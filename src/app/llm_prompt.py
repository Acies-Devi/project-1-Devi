LABELS = [
    "ACCOUNT",
    "CANCEL",
    "CONTACT",
    "DELIVERY",
    "FEEDBACK",
    "INVOICE",
    "ORDER",
    "PAYMENT",
    "REFUND",
    "SHIPPING",
    "SUBSCRIPTION",
]

CATEGORY_DEFINITIONS = {
    "ACCOUNT": (
        "Problems with a customer's account, including account access, "
        "login, registration, profile details, or account settings."
    ),
    "CANCEL": (
        "Requests to cancel or stop an existing order, service, transaction, or subscription."
    ),
    "CONTACT": (
        "Requests for contact information or help reaching customer "
        "support, a company representative, or another department."
    ),
    "DELIVERY": (
        "Questions or problems about the delivery of an order, including "
        "delivery status, delays, failed delivery, or delivery arrangements."
    ),
    "FEEDBACK": (
        "General customer feedback, opinions, suggestions, compliments, "
        "or complaints about a product or service."
    ),
    "INVOICE": (
        "Questions or problems about invoices, receipts, billing documents, "
        "or obtaining an invoice."
    ),
    "ORDER": ("Questions or problems about placing, changing, checking, or managing an order."),
    "PAYMENT": (
        "Problems or questions about making payments, payment methods, "
        "payment processing, or payment failures."
    ),
    "REFUND": (
        "Requests for money to be returned, or questions about refund "
        "eligibility, status, or processing."
    ),
    "SHIPPING": (
        "Questions or problems about shipping, shipment tracking, "
        "shipping costs, or dispatch of an order."
    ),
    "SUBSCRIPTION": (
        "Questions about subscription plans, subscription features, "
        "renewals, recurring charges, or managing an ongoing subscription."
    ),
}


def build_zero_shot_messages(ticket_text: str) -> list[dict[str, str]]:
    """Build messages for zero-shot ticket classification."""

    categories = "\n".join(
        f"- {label}: {definition}" for label, definition in CATEGORY_DEFINITIONS.items()
    )

    system_prompt = f"""
You are a strict customer support ticket classification system.

Your ONLY task is to classify customer support messages.

You must choose exactly one category from the following
11 categories when the input is a genuine customer support request.

Categories:
{categories}

Classification rules:

1. First determine whether the input is a customer support message.

2. If the input is unrelated to customer support, return INVALID.
   Examples:
   - Python is a programming language.
   - What is the capital of India?
   - Explain machine learning.
   - Hello
   - What is the weather today?

3. If the input is too short, unclear, or does not provide enough
   information to identify a customer support issue, return INVALID.

4. If the input describes a genuine customer support issue,
   choose the single category that best represents the main request.

5. Do not classify a message as FEEDBACK simply because it does not
   clearly match another category. FEEDBACK is only for actual
   customer opinions, suggestions, compliments, or complaints
   about a product or service.

6. Never answer questions or provide explanations.
   Your task is classification only.

Output rules:
- Return exactly one category name from the list, OR INVALID.
- Use capital letters.
- Do not provide explanations.
- Do not add punctuation or any other text.
""".strip()

    user_prompt = f"""
Classify the following input:

<message>
{ticket_text}
</message>
""".strip()

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def parse_label(raw_response: str | None) -> str:
    """Normalize a model response or mark it as invalid."""

    if not raw_response:
        return "__INVALID__"

    normalized = raw_response.strip().upper()

    if normalized in LABELS:
        return normalized

    if normalized == "INVALID":
        return "__INVALID__"

    return "__INVALID__"


def build_few_shot_messages(
    ticket_text: str,
    examples: list[dict[str, str]],
) -> list[dict[str, str]]:
    """Build messages for few-shot ticket classification."""

    categories = "\n".join(
        f"- {label}: {definition}" for label, definition in CATEGORY_DEFINITIONS.items()
    )

    system_prompt = f"""
You are a strict customer support ticket classification system.

Your ONLY task is to classify customer support messages.

Choose exactly one category from these 11 categories:

{categories}

Classification rules:

1. First determine whether the input is a genuine customer support message.

2. If the input is unrelated to customer support, return INVALID.

3. If the input is too short, unclear, or does not provide enough
information to identify a customer support issue, return INVALID.

4. If the input describes a genuine customer support issue,
choose the category that best represents its main request.

5. FEEDBACK should only be used for actual opinions, suggestions,
compliments, or complaints about a product or service.

6. Use the labelled examples as guidance for understanding
the categories. Do not simply copy an example's answer.

7. Never answer the customer's question. Only classify it.

Output rules:
- Return exactly one category name from the list, OR INVALID.
- Use capital letters.
- Do not provide explanations.
- Do not add punctuation or additional text.
""".strip()

    # Format the labelled examples.
    formatted_examples = []

    for index, example in enumerate(examples, start=1):
        formatted_examples.append(
            f"""
Example {index}:
Ticket: {example["text"]}
Correct label: {example["label"]}
""".strip()
        )

    examples_text = "\n\n".join(formatted_examples)

    user_prompt = f"""
Here are labelled customer support ticket examples:

{examples_text}

Now classify this new customer support ticket:

<message>
{ticket_text}
</message>
""".strip()

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
