from io import BytesIO
import unittest

import numpy as np

from src.formats.codec import Encoded, dequantize, quantize
from src.quantization.hessian import quantize_hessian
from src.quantization.oracle import oracle_block
from benchmarks.model.overlay import _rewrite_tensor


class RecoveryTests(unittest.TestCase):
    def test_oracle_improves_discretized_weighted_objective(self):
        rng = np.random.default_rng(34)
        x = rng.normal(size=40).astype(np.float32)
        w = rng.uniform(.1, 1., size=40)
        _, q = oracle_block(x, w, ratio=3.)
        nearest = dequantize(quantize(x, importance=w, ratio=3.))
        def sse(a):
            return np.dot(w, (x - a)**2)

        self.assertLessEqual(sse(q), sse(nearest) + 1e-13)
        level, result = oracle_block(np.tile([-.125, 0, .125, 0, -.125], 8))
        self.assertGreater(level, 0)
        np.testing.assert_array_equal(result, np.tile([-.125, 0, .125, 0, -.125], 8))

    def test_hessian_refinement_preserves_payload_and_reduces_objective(self):
        rng = np.random.default_rng(41)
        weights = rng.normal(size=(11, 137)).astype(np.float32)
        matrix = rng.normal(size=(2, 80, 80))
        covariance = matrix @ matrix.transpose(0, 2, 1) / 80

        def objective(packet):
            error = np.pad(dequantize(packet) - weights, ((0, 0), (0, 23))).reshape(-1, 2, 80)
            return np.einsum("rbi,bij,rbj->", error, covariance, error)

        for order in (False, True):
            initial = quantize_hessian(weights, covariance, block_width=80, activation_order=order, sweeps=0)
            result = quantize_hessian(weights, covariance, block_width=80, activation_order=order, sweeps=2)
            self.assertEqual(len(result.payload), 11 * 40)
            self.assertLess(objective(result), objective(initial))

    def test_grouped_ratios_preserve_reconstruction(self):
        weights = np.random.default_rng(13).normal(size=(11, 137))
        ratios = np.repeat([2., 4., 6.], 4)[:11]
        grouped = quantize(weights, ratio=ratios, ratio_group=4)
        individual = quantize(weights, ratio=ratios)
        self.assertEqual(len(grouped.payload), 11 * 40 + 3)
        np.testing.assert_array_equal(dequantize(Encoded.from_bytes(grouped.to_bytes())), dequantize(individual))
        with self.assertRaises(ValueError):
            quantize(weights, ratio=ratios, ratio_group=3)

    def test_row_overlay_preserves_neighbor_bytes_and_scale_metadata(self):
        rng = np.random.default_rng(39)
        old = quantize(rng.normal(size=(6, 83)))
        new = quantize(rng.normal(size=(3, 83)), global_scale=.75, ratio=3.)
        data = old.to_bytes()
        out = BytesIO()
        parts = _rewrite_tensor(BytesIO(data), out, {"shape": [6, 83], "encoding": "mxt-h2", "parts": [len(data)]},
                                new, np.array([0, 3, 4]))
        out.seek(0)
        restored = np.concatenate([dequantize(Encoded.from_bytes(out.read(n))) for n in parts])
        expected = dequantize(old)
        expected[[0, 3, 4]] = dequantize(new)
        np.testing.assert_array_equal(restored, expected)

    def test_covariance_and_paired_transforms(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is unavailable")

        from src.quantization.hessian import covariance_blocks
        from src.quantization.transforms import transform

        x = torch.arange(24, dtype=torch.float32).reshape(3, 8)
        observed = covariance_blocks(x, 4)
        torch.testing.assert_close(observed[0], x[:, :4].T @ x[:, :4])
        torch.testing.assert_close(observed[1], x[:, 4:].T @ x[:, 4:])
        for kind in ("hadamard", "orthogonal", "permutation", "activation-grouping"):
            apply, _ = transform(kind, 8, block=4, importance=x.square().mean(0).numpy())
            torch.testing.assert_close(apply(x) @ apply(x).T, x @ x.T)


if __name__ == "__main__":
    unittest.main()
