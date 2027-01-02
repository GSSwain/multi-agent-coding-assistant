import unittest

from shop.cart import Cart


class CartTest(unittest.TestCase):
    def test_empty_cart_costs_nothing(self):
        self.assertEqual(Cart().subtotal_cents(), 0)

    def test_subtotal_adds_up_items(self):
        cart = Cart()
        cart.add("mug", 1250, 2)
        cart.add("pen", 199)
        self.assertEqual(cart.subtotal_cents(), 2699)

    def test_remove_takes_item_out(self):
        cart = Cart()
        cart.add("mug", 1250)
        cart.remove("mug")
        self.assertEqual(cart.subtotal_cents(), 0)

    def test_quantity_must_be_positive(self):
        with self.assertRaises(ValueError):
            Cart().add("mug", 1250, 0)


if __name__ == "__main__":
    unittest.main()
