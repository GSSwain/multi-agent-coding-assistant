"""Invoice lines."""

from reports.money import format_money


def invoice_line(name: str, amount_cents: int) -> str:
    """Return one invoice line, such as ``Mug: $12.50``."""
    return f"{name}: {format_money(amount_cents)}"
