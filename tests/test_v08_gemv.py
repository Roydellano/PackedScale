import unittest

import numpy as np

from benchmarks.model.v08_gemv import join_bits


class GemvStreamTests(unittest.TestCase):
    def test_join_parts_at_unaligned_offsets(self):
        parts = [([1, 0, 1], 3), ([0] * 5 + [1, 1, 0, 1, 0], 10), ([0, 1, 1, 0, 1, 1], 6)]
        packed = [(np.packbits(values, bitorder="little").tobytes(), length) for values, length in parts]
        expected = np.concatenate([values for values, _ in parts])
        actual = np.unpackbits(join_bits(packed), bitorder="little")
        np.testing.assert_array_equal(actual[:len(expected)], expected)
        self.assertFalse(actual[len(expected):].any())

    def test_reject_invalid_part_padding(self):
        with self.assertRaisesRegex(ValueError, "length or padding"):
            join_bits([(b"\xff", 3)])
