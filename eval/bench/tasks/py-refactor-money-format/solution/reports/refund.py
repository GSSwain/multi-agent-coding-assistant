"""Refund messages."""

from reports.money import format_money


def refund_message(order_id: str, refund_cents: int) -> str:
    """Return the message sent to a customer after a refund."""
    if refund_cents <= 0:
        raise ValueError("refund_cents must be positive")
    return f"Order {order_id}: we refunded {format_money(refund_cents)}."
