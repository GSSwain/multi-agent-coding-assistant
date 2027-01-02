"""Shopping cart with prices in whole cents."""

from __future__ import annotations

FIVEOFF_MINIMUM_CENTS = 2000
COUPONS = frozenset({"SAVE10", "FIVEOFF"})


class Cart:
    """Holds items by SKU and adds up their price."""

    def __init__(self) -> None:
        self._items: dict[str, tuple[int, int]] = {}
        self._coupon: str | None = None

    def add(self, sku: str, unit_price_cents: int, quantity: int = 1) -> None:
        """Add ``quantity`` of an item. Adding a SKU again increases its quantity."""
        if quantity < 1:
            raise ValueError("quantity must be at least 1")
        if unit_price_cents < 0:
            raise ValueError("unit_price_cents must not be negative")
        _, existing = self._items.get(sku, (unit_price_cents, 0))
        self._items[sku] = (unit_price_cents, existing + quantity)

    def remove(self, sku: str) -> None:
        """Remove an item completely. Raises ``KeyError`` if it is not in the cart."""
        del self._items[sku]

    def subtotal_cents(self) -> int:
        """Return the price of all items."""
        return sum(price * quantity for price, quantity in self._items.values())

    def apply_coupon(self, code: str) -> None:
        """Apply a coupon, replacing any earlier one. Raises ``ValueError`` if unknown."""
        normalized = code.strip().upper()
        if normalized not in COUPONS:
            raise ValueError(f"Unknown coupon code: {code!r}")
        self._coupon = normalized

    def total_cents(self) -> int:
        """Return the subtotal minus the coupon discount."""
        subtotal = self.subtotal_cents()
        if self._coupon == "SAVE10":
            return subtotal - subtotal // 10
        if self._coupon == "FIVEOFF" and subtotal >= FIVEOFF_MINIMUM_CENTS:
            return subtotal - 500
        return subtotal
