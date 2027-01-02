"""Monthly statements."""

from reports.money import format_money


def statement(entries: list[tuple[str, int]]) -> str:
    """Return one line per entry, followed by the balance."""
    lines = [f"{label}: {format_money(cents)}" for label, cents in entries]
    balance = sum(cents for _, cents in entries)
    lines.append(f"Balance: {format_money(balance)}")
    return "\n".join(lines)
