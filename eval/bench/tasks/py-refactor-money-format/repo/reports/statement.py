"""Monthly statements."""


def statement(entries: list[tuple[str, int]]) -> str:
    """Return one line per entry, followed by the balance."""
    lines = []
    balance = 0
    for label, cents in entries:
        balance += cents
        sign = "-" if cents < 0 else ""
        whole, rest = divmod(abs(cents), 100)
        lines.append(f"{label}: {sign}${whole:,}.{rest:02d}")
    sign = "-" if balance < 0 else ""
    whole, rest = divmod(abs(balance), 100)
    lines.append(f"Balance: {sign}${whole:,}.{rest:02d}")
    return "\n".join(lines)
