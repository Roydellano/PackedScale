import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from benchmarks.model.mxda import Inventory, allocate
from benchmarks.model.repack_scalar import repack_packet
from src.formats.codec import Encoded, dequantize
from src.formats.scalar import Layout, _pack, encode, pack_digits, unpack_digits
from src.formats.vector_scalar import VectorLayout, encode as encode_vector


class AdaptiveFormats(unittest.TestCase):
    def test_larger_words_match_integer_bitstream(self):
        rng = np.random.default_rng(1729)
        for family, radix, sizes in (
            ("mxq-scalar", 5, ((9, 21), (12, 28), (13, 31))),
            ("mx7", 7, ((2, 6), (4, 12), (5, 15), (6, 17), (8, 23), (16, 45))),
        ):
            for count, bits in sizes:
                with self.subTest(family=family, word=count):
                    layout = Layout(family, count, packing=f"{count}x{bits}")
                    digits = rng.integers(0, radix, (7, count), dtype=np.uint8)
                    digits[-1] = radix - 1
                    integers = [sum(int(v)*radix**place for place, v in enumerate(row)) for row in digits]
                    packed = sum(value << (bits*i) for i, value in enumerate(integers))
                    body = packed.to_bytes((bits*len(digits)+7)//8, "little")
                    self.assertEqual(pack_digits(digits, layout), body)
                    np.testing.assert_array_equal(unpack_digits(body, digits.size, layout), digits.flatten())
                    with self.assertRaises(ValueError):
                        unpack_digits(_pack(np.array([radix**count], dtype=np.uint64), bits), count, layout)

    def test_repacking_keeps_scaling_and_row_tail(self):
        x = np.random.default_rng(1729).normal(size=(3, 163)).astype(np.float32)
        layout = Layout("mx7", 80, packing="10x29")
        packet = encode(x, layout, np.arange(-3, 4), normalization=.42)
        converted = repack_packet(packet, "16x45")
        self.assertLess(len(converted.payload), len(packet.payload))
        np.testing.assert_array_equal(dequantize(packet), dequantize(Encoded.from_bytes(converted.to_bytes())))
        with self.assertRaises(ValueError):
            repack_packet(packet, "6x17")

    def test_serialized_vector_modes(self):
        x = np.array([[1., -1., 1., -1., 1.], [-1., 1., -1., 1., -1.]], dtype=np.float32)
        pair = np.array([[1., -1.], [-1., 1.]], dtype=np.float32)
        vectors = np.tile(pair, 2)
        for mode, book in (("flat", [vectors]), ("product", [pair, pair]), ("additive", [vectors, vectors*0])):
            for dtype in ("f2", "i1"):
                layout = VectorLayout(4, 8, (1,)*len(book), mode=mode, scale_bits=4, dtype=dtype)
                with self.subTest(mode=mode, dtype=dtype):
                    packet = encode_vector(x, layout, book, method="exact")
                    serialized = Encoded.from_bytes(packet.to_bytes())
                    np.testing.assert_array_equal(dequantize(serialized), x)
                    with self.assertRaises(ValueError):
                        dequantize(Encoded.from_bytes(packet.to_bytes()[:-1]))

    def test_vector_archive_loads_its_shared_float_dictionary(self):
        try:
            import torch
            from transformers import GPT2Config, GPT2LMHeadModel
        except ImportError:
            self.skipTest("model dependencies are unavailable")
        from benchmarks.model.checkpoint import load_model, pack
        from benchmarks.model.source import Snapshot

        dictionary = np.array([[0, 0, 0, 0], [1, -1, 1, -1]], dtype=np.float32)
        layout = VectorLayout(4, 8, (1,))
        with TemporaryDirectory(dir=Path.cwd()) as temp:
            root = Path(temp)
            config = GPT2Config(vocab_size=24, n_embd=16, n_layer=1, n_head=2, n_positions=16,
                                bos_token_id=0, eos_token_id=1)
            GPT2LMHeadModel(config).bfloat16().save_pretrained(root/"source")

            def settings(_name, _tensor, _diagonal):
                return {"layout": layout, "books": [dictionary]}

            with Snapshot(root/"source") as source:
                manifest = pack(source, root/"packed", codec="mxt-vector", scalar_settings=settings)
            self.assertEqual(manifest["scalar_metadata"]["bytes"], dictionary.size * 2)
            model = load_model(root/"packed", "cpu", archive=True)
            self.assertIs(model.get_input_embeddings().weight, model.get_output_embeddings().weight)
            self.assertTrue(torch.isfinite(model(input_ids=torch.tensor([[0, 1, 2]])).logits).all())

    def test_budgeted_composition_and_dictionary_deduplication(self):
        metrics = {"first": {"low": {"bytes": 10, "mse": 2}, "high": {"bytes": 20, "mse": 0}},
                   "second": {"low": {"bytes": 10, "mse": 1}, "high": {"bytes": 20, "mse": 0}}}
        assignment = allocate(metrics, 30, granularity="tensor", objective="mse")
        self.assertEqual(assignment, {"first": "high", "second": "low"})
        with self.assertRaises(ValueError):
            allocate(metrics, 19, granularity="tensor", objective="mse")
        with TemporaryDirectory(dir=Path.cwd()) as temp:
            root = Path(temp)
            paths = {}
            for tier, prefix in (("low", b"L"), ("high", b"H")):
                paths[tier] = path = root / tier
                path.mkdir()
                (path / "config.json").write_bytes(b"{}")
                (path / "weights.bin").write_bytes(prefix + b"0" + prefix + b"1")
                (path / "scalar-codebooks.bin").write_bytes(b"book")
                entries = [{"name": name, "shape": [1, 6], "dtype": "BF16", "encoding": "mx7",
                            "offset": 2*i, "bytes": 2, "parts": [2],
                            "scalar_table": {"offset": 0, "bytes": 4}}
                           for i, name in enumerate(metrics)]
                (path / "manifest.json").write_text(json.dumps({
                    "source": "tiny", "revision": "test", "parameter_count": 12, "tensors": entries}))
            inventory = Inventory(paths)
            target = root / "packed"
            with self.assertRaises(ValueError):
                inventory.compose(assignment, target, budget=10)
            self.assertFalse(target.exists())
            storage = inventory.compose(assignment, target, budget=10000)
            self.assertEqual((target / "weights.bin").read_bytes(), b"H0L1")
            self.assertEqual((target / "scalar-codebooks.bin").read_bytes(), b"book")
            self.assertEqual(storage["bytes"], sum(p.stat().st_size for p in target.iterdir()))

    def test_signed_decoder_diagnostics_distinguish_mean_and_channel_bias(self):
        try:
            import torch
        except ImportError:
            self.skipTest("model dependencies are unavailable")
        from benchmarks.model.evaluate import diagnostics

        logits = torch.arange(10).reshape(2, 5).float()
        expected = torch.ones(2, 3)
        candidate = expected + torch.tensor([1., -1., 1.])
        with patch("benchmarks.model.evaluate._trace", return_value=(logits, {"0": candidate})):
            stats, _ = diagnostics(None, [[0, 1, 2]], 2, [(logits, {"0": expected})])
        self.assertAlmostEqual(stats["layers"]["0"]["signed_error_over_rms"], 1/3)
        self.assertAlmostEqual(stats["layers"]["0"]["channel_bias_over_rms"], 1.)


if __name__ == "__main__":
    unittest.main()
