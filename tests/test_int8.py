"""Static INT8 spec: rounding, saturation, and reference maths.

The RTL testbench (rtl/tb_int8_dot4.sv) checks the hardware against
the same reference; these tests pin the reference itself.
"""

import unittest

import numpy as np

from src.int8_reference import dot4_reference, power_of_two_scale, quantise, requantise


class TestInt8Reference(unittest.TestCase):
    def test_rounding_half_away_from_zero(self):
        self.assertEqual(int(requantise(np.array([3]), 1)[0]), 2)
        self.assertEqual(int(requantise(np.array([-3]), 1)[0]), -2)
        self.assertEqual(int(requantise(np.array([2]), 1)[0]), 1)

    def test_saturation(self):
        self.assertEqual(int(requantise(np.array([100000]), 0)[0]), 127)
        self.assertEqual(int(requantise(np.array([-100000]), 0)[0]), -128)

    def test_relu_after_requantise(self):
        self.assertEqual(int(requantise(np.array([-50]), 0, relu=True)[0]), 0)

    def test_dot_product_and_bias(self):
        result, acc = dot4_reference([10, -20, 30, 0], [2, 3, -1, 99],
                                     bias=100, shift=0)
        self.assertEqual(acc, 100 + 20 - 60 - 30)
        self.assertEqual(result, 30)

    def test_scale_covers_range(self):
        scale, _shift = power_of_two_scale(3.0)
        self.assertLessEqual(3.0 / scale, 127)
        self.assertEqual(quantise(np.array([3.0]), scale)[0],
                         round(3.0 / scale))

    def test_quantise_saturates(self):
        self.assertEqual(quantise(np.array([1000.0]), 1.0)[0], 127)
        self.assertEqual(quantise(np.array([-1000.0]), 1.0)[0], -128)


if __name__ == "__main__":
    unittest.main()
