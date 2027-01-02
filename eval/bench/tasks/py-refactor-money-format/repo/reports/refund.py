"""Refund messages."""


def refund_message(order_id: str, refund_cents: int) -> str:
    """Return the message sent to a customer after a refund."""
    if refund_cents <= 0:
        raise ValueError("refund_cents must be positive")
    dollars = refund_cents // 100
    cents = refund_cents % 100
    return f"Order {order_id}: we refunded ${dollars:,}.{cents:02d}."
