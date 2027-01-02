"""Invoice lines."""


def invoice_line(name: str, amount_cents: int) -> str:
    """Return one invoice line, such as ``Mug: $12.50``."""
    sign = "-" if amount_cents < 0 else ""
    whole, rest = divmod(abs(amount_cents), 100)
    return f"{name}: {sign}${whole:,}.{rest:02d}"
