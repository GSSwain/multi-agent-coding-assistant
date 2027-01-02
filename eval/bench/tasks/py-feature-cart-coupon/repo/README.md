# Shop

A small shopping cart library. Prices are whole cents.

```python
from shop.cart import Cart

cart = Cart()
cart.add("mug", unit_price_cents=1250, quantity=2)
cart.subtotal_cents()  # 2500
```

Run the tests with `python -m unittest discover -s tests -t .`.
