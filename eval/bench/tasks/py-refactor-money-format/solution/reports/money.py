"""Format amounts of money."""


def format_money(cents: int) -> str:
    """Return whole cents as dollars, such as ``-$1,234.56``."""
    sign = "-" if cents < 0 else ""
    whole, rest = divmod(abs(cents), 100)
    return f"{sign}${whole:,}.{rest:02d}"
