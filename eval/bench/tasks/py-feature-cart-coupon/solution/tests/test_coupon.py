import unittest

from shop.cart import Cart


class CouponTest(unittest.TestCase):
    def test_save10_rounds_discount_down(self):
        cart = Cart()
        cart.add("pen", 199)
        cart.apply_coupon("SAVE10")
        self.assertEqual(cart.total_cents(), 180)

    def test_unknown_code_is_rejected(self):
        with self.assertRaises(ValueError):
            Cart().apply_coupon("NOPE")
