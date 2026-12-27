"""Static INT8 spec: rounding, saturation, and reference maths.

The RTL testbench (rtl/tb_int8_dot4.sv) checks the hardware against
the same reference; these tests pin the reference itself.
"""

import unittest

import numpy as np

from src.int8_reference import (INT32_MAX, INT32_MIN, dot4_reference,
                                power_of_two_scale, quantise, requantise,
                                round_half_away)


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


    def test_int32_boundaries_do_not_overflow(self):
        # The old RTL overflow case, pinned in the reference too.
        self.assertEqual(int(requantise(np.array([INT32_MAX]), 1)[0]), 127)
        self.assertEqual(int(requantise(np.array([INT32_MIN]), 1)[0]), -128)
        self.assertEqual(int(requantise(np.array([INT32_MIN]), 31)[0]), -1)
        self.assertEqual(int(requantise(np.array([1 << 30]), 31)[0]), 1)
        self.assertEqual(int(requantise(np.array([-(1 << 30)]), 31)[0]), -1)

    def test_bias_rounding_is_half_away_not_bankers(self):
        # np.round(2.5)=2 and np.round(-2.5)=-2; spec says 3 and -3.
        self.assertEqual(round_half_away(np.array([2.5, -2.5, 0.5])).tolist(),
                         [3.0, -3.0, 1.0])

    def test_illegal_domain_rejected(self):
        with self.assertRaises(ValueError):
            requantise(np.array([10]), -1)      # no left shifts
        with self.assertRaises(ValueError):
            requantise(np.array([10]), 32)      # RTL port is 5 bits
        with self.assertRaises(ValueError):
            requantise(np.array([INT32_MAX + 1]), 0)
        with self.assertRaises(ValueError):
            dot4_reference([1, 2], [1, 2], bias=0, shift=0)  # not mult of 4
        with self.assertRaises(ValueError):
            dot4_reference([128, 0, 0, 0], [1, 0, 0, 0], bias=0, shift=0)
        with self.assertRaises(ValueError):
            dot4_reference([127] * 4, [127] * 4, bias=INT32_MAX, shift=0)

    def test_fractional_bias_and_accumulator_rejected(self):
        # Audit probe: bias 1.9 used to truncate silently to 1.
        with self.assertRaises(ValueError):
            dot4_reference([1, 0, 0, 0], [1, 0, 0, 0], bias=1.9, shift=0)
        with self.assertRaises(ValueError):
            requantise(np.array([1.9]), 0)
        with self.assertRaises(ValueError):
            requantise(np.array([np.nan]), 0)
        with self.assertRaises(ValueError):
            dot4_reference([1.5, 0, 0, 0], [1, 0, 0, 0], bias=0, shift=0)
        with self.assertRaises(ValueError):
            dot4_reference([True, 0, 0, 0], [1, 0, 0, 0], bias=0, shift=0)
        # Integer-valued floats remain legal.
        result, _ = dot4_reference([1, 0, 0, 0], [1, 0, 0, 0],
                                   bias=2.0, shift=0)
        self.assertEqual(result, 3)

    def test_exported_model_artifact_hash_and_parity(self):
        import json
        from pathlib import Path
        from scripts.export_int8_model import canonical_hash
        model = json.loads(Path("data/int8_model.json").read_text())
        payload = {k: v for k, v in model.items() if k != "payload_sha256"}
        self.assertEqual(canonical_hash(payload), model["payload_sha256"])
        self.assertEqual(len(model["weights1"]), 64)
        self.assertEqual(len(model["weights1"][0]), 40)
        self.assertEqual(len(model["weights2"]), 9)
        self.assertEqual(len(model["samples"]), 216)
        # Representative: every class, 24 each. The old 16-sample
        # slice was all benign (split ordering), now superseded.
        self.assertEqual(set(model["class_counts"].values()), {24})
        self.assertEqual(len(model["class_counts"]), 9)
        # Recompute every sample from exported integers alone.
        for sample in model["samples"]:
            hidden = []
            for neuron in range(64):
                value, _ = dot4_reference(
                    sample["quantised_inputs"], model["weights1"][neuron],
                    model["bias1"][neuron], model["shift1"], relu=True)
                hidden.append(value)
            self.assertEqual(hidden, sample["hidden"])
            scores = []
            for neuron in range(9):
                value, _ = dot4_reference(
                    hidden, model["weights2"][neuron],
                    model["bias2"][neuron], model["shift2"])
                scores.append(value)
            self.assertEqual(scores, sample["scores"])


if __name__ == "__main__":
    unittest.main()
