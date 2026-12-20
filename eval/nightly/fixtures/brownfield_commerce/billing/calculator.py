from typing import Sequence

from billing.models import LineItem


def calculate_invoice_total(items: Sequence[LineItem], tax_rate: float = 0.10) -> float:
    subtotal = sum(item.quantity * item.unit_price for item in items)
    return round(subtotal * (1.0 + tax_rate), 2)
