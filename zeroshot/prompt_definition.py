"""Ticket classification labels and category definitions."""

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
        "Problems or questions about customer accounts, "
        "including account access, profile details, and account information."
    ),
    "CANCEL": ("Requests to cancel an order, service, booking, or an existing agreement."),
    "CONTACT": ("Questions about contacting customer support or communicating with the company."),
    "DELIVERY": (
        "Questions or problems related to delivery status, delivery delays, "
        "delivery attempts, or receiving a package."
    ),
    "FEEDBACK": (
        "Customer opinions, suggestions, compliments, complaints, "
        "or general feedback about products or services."
    ),
    "INVOICE": ("Questions about invoices, billing documents, receipts, or invoice corrections."),
    "ORDER": ("Questions about placing, modifying, tracking, or managing an order."),
    "PAYMENT": (
        "Problems or questions about payment methods, payment processing, "
        "failed transactions, or payment confirmation."
    ),
    "REFUND": (
        "Requests for money back, refund status, refund delays, or refund-related problems."
    ),
    "SHIPPING": (
        "Questions about shipping methods, shipping fees, tracking information, "
        "or shipment-related problems."
    ),
    "SUBSCRIPTION": (
        "Questions about subscription plans, renewals, recurring charges, "
        "upgrades, downgrades, or subscription management."
    ),
}
