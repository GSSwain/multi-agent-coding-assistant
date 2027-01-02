import unittest

from shop.cart import Cart


def cart_with(subtotal):
    cart = Cart()
    cart.add("item", subtotal)
    return cart


class CouponHiddenTest(unittest.TestCase):
    def test_total_without_coupon_is_subtotal(self):
        self.assertEqual(cart_with(1999).total_cents(), 1999)

    def test_save10(self):
        cart = cart_with(5000)
        cart.apply_coupon("SAVE10")
        self.assertEqual(cart.total_cents(), 4500)

    def test_save10_rounds_discount_down(self):
        cart = cart_with(199)
        cart.apply_coupon("SAVE10")
        self.assertEqual(cart.total_cents(), 180)

    def test_fiveoff_at_minimum(self):
        cart = cart_with(2000)
        cart.apply_coupon("FIVEOFF")
        self.assertEqual(cart.total_cents(), 1500)

    def test_fiveoff_below_minimum_then_above(self):
        cart = cart_with(1999)
        cart.apply_coupon("FIVEOFF")
        self.assertEqual(cart.total_cents(), 1999)
        cart.add("extra", 1)
        self.assertEqual(cart.total_cents(), 1500)

    def test_code_ignores_case_and_spaces(self):
        cart = cart_with(1000)
        cart.apply_coupon("  save10 ")
        self.assertEqual(cart.total_cents(), 900)

    def test_unknown_code_keeps_existing_coupon(self):
        cart = cart_with(1000)
        cart.apply_coupon("SAVE10")
        with self.assertRaises(ValueError):
            cart.apply_coupon("NOPE")
        self.assertEqual(cart.total_cents(), 900)

    def test_second_coupon_replaces_first(self):
        cart = cart_with(3000)
        cart.apply_coupon("SAVE10")
        cart.apply_coupon("FIVEOFF")
        self.assertEqual(cart.total_cents(), 2500)

    def test_subtotal_ignores_discount(self):
        cart = cart_with(5000)
        cart.apply_coupon("SAVE10")
        self.assertEqual(cart.subtotal_cents(), 5000)

    def test_empty_cart_with_coupon(self):
        cart = Cart()
        cart.apply_coupon("SAVE10")
        self.assertEqual(cart.total_cents(), 0)
