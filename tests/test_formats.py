import unittest

import numpy as np

from src.formats.codec import Encoded, FORMATS, HIERARCHICAL, dequantize, dequantize_torch, quantize
from src.formats.packing import pack_ternary, unpack_ternary
from src.formats.scales import SCALE_NAMES, decode_scales, encode_scales, scale_table


class FormatTests(unittest.TestCase):
    def test_all_ternary_codes_roundtrip_and_reject_invalid(self):
        codes = np.arange(243, dtype=np.uint8)
        np.testing.assert_array_equal(pack_ternary(unpack_ternary(codes)), codes)
        self.assertEqual(pack_ternary([-1, 0, 1, 0, -1]).item(), 48)
        for code in range(243, 256):
            with self.assertRaises(ValueError):
                unpack_ternary([code])

    def test_scale_roundtrips(self):
        for name in SCALE_NAMES:
            options = np.linspace(.01, 10, 256)
            table = scale_table(name, options)
            np.testing.assert_array_equal(decode_scales(encode_scales(table, name, options), name, options), table)
        with self.assertRaises(ValueError):
            decode_scales([255], "e8m0")

    def test_exact_mxt_h2_bytes_and_padding(self):
        groups = np.tile([-1., 0, 1, 0, -1], (8, 1))
        groups[1::2] *= 2
        block = groups.ravel()
        encoded = quantize(block, scale="e8m0")
        self.assertEqual(encoded.payload, bytes([48] * 8 + [127, 0b10101010]))
        np.testing.assert_array_equal(dequantize(encoded), block)
        for shape in ((2, 81), (80,), (4, 3, 1), ()):
            original = np.zeros(shape)
            packet = quantize(original)
            np.testing.assert_array_equal(dequantize(Encoded.from_bytes(packet.to_bytes())), original)
        corrupted = Encoded((40,), "mxt-h2", b"\xff" + encoded.payload[1:], "e8m0")
        with self.assertRaises(ValueError):
            dequantize(corrupted)

    def test_weighted_exhaustive_matches_independent_enumeration(self):
        rng = np.random.default_rng(12)
        x = rng.normal(size=(8, 5)).astype(np.float32)
        weights = rng.uniform(0, 3, size=(8, 5))
        weights[2] = 0
        scales = scale_table("e4m4")[:, None, None]
        minimum_errors = []
        for ratio in (1.25, 2, 6):
            for scale in scales:
                amplitudes = np.array([-1, 0, 1]) * scale[..., None]
                low = (np.min((x[..., None] - amplitudes) ** 2, axis=-1) * weights).sum(axis=-1)
                high = (np.min((x[..., None] - amplitudes * ratio) ** 2, axis=-1) * weights).sum(axis=-1)
                minimum_errors.append(np.minimum(low, high).sum())
            encoded = quantize(x.ravel(), ratio=ratio, importance=weights.ravel())
            reconstruction = dequantize(encoded).reshape(8, 5)
            self.assertAlmostEqual(np.sum((x - reconstruction) ** 2 * weights), min(minimum_errors), places=12)
            minimum_errors.clear()

    def test_variants_storage_and_channel_ratios(self):
        original = np.random.default_rng(77).normal(size=(8, 80))
        for name, bpw in zip(HIERARCHICAL, (1.8, 1.9, 2, 2.05, 2.3, 2.8)):
            packet = quantize(original, name, method="fast")
            self.assertAlmostEqual(len(packet.payload) * 8 / original.size, bpw)
        ratios = [1.25, 2, 3, 8, 1.5, 2, 4, 6]
        packet = quantize(original, ratio=ratios)
        expected = [dequantize(quantize(row, ratio=ratio)) for row, ratio in zip(original, ratios)]
        np.testing.assert_array_equal(dequantize(Encoded.from_bytes(packet.to_bytes())), expected)

    def test_baselines_and_extreme_values(self):
        original = np.random.default_rng(37).normal(size=(4, 137))
        for name in FORMATS:
            encoded = quantize(original, name, method="fast")
            result = dequantize(Encoded.from_bytes(encoded.to_bytes()))
            self.assertTrue(np.isfinite(result).all(), name)
            self.assertLess(np.square(result - original).mean(), 0.5, name)
        x = np.array([np.finfo(np.float32).max, np.nextafter(np.float32(0), np.float32(1)), -1.])
        with np.errstate(all="raise"):
            self.assertTrue(np.isfinite(dequantize(quantize(x, scale="e8m0"))).all())

    def test_gpu_exhaustive_matches_cpu(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is unavailable")
        if not torch.cuda.is_available():
            self.skipTest("CUDA is unavailable")
        rng = np.random.default_rng(5)
        x = rng.normal(size=(7, 121)).astype(np.float32)
        w = rng.uniform(0, 1, 121)
        expected = quantize(x, scale="e8m0", ratio=2, importance=w)
        result = quantize(x, scale="e8m0", ratio=2, importance=w, device="cuda")
        self.assertEqual(result.payload, expected.payload)
        np.testing.assert_array_equal(dequantize_torch(result).cpu().numpy(), dequantize(expected))


if __name__ == "__main__":
    unittest.main()
