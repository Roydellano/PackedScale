import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.formats.codec import Encoded, dequantize
from src.formats.scalar import FAMILIES, Layout, decode_block, encode, fields, pack_digits, scale_grid, unpack_digits
from src.quantization.scalar import exact_float, solve


class IntermediateFormats(unittest.TestCase):
    def test_golden_words_and_padding(self):
        layout = Layout("mxi2", 10)
        self.assertEqual(pack_digits(np.array([0, 1, 2, 3]), layout), b"\xe4")
        layout = Layout("mx6", 15, 8, "3x8")
        self.assertEqual(pack_digits(np.array([5, 4, 3]), layout), b"\x89")
        with self.assertRaises(ValueError):
            unpack_digits(b"\xd8", 3, layout)
        with self.assertRaises(ValueError):
            unpack_digits(b"\x80", 1, Layout("mxi2", 16))
        with self.assertRaises(ValueError):
            unpack_digits(b"\x07", 1, Layout("mx7", 20))

    def test_layouts_and_small_matrices(self):
        rng = np.random.default_rng(1729)
        x = rng.normal(0, .02, size=(3, 83)).astype(np.float32)
        layouts = [Layout("mxi2", s, b, scale="log-relative" if b < 8 else "e4m4")
                   for s in (10, 16, 20, 32, 40, 64, 128) for b in (4, 6, 8)]
        layouts += [Layout("mxq-scalar", 20, 8, "5x12"), Layout("mxq-scalar", 36, 8, "6x14"),
                    Layout("mxq-scalar", 39, 8, "3x7"), Layout("mx6", 15, 8, "3x8"),
                    Layout("mx6", 35, 8, "5x13"), Layout("mx7", 20, 8, "10x29"),
                    Layout("mx7", 40), Layout("int3", 40)]
        for layout in layouts:
            with self.subTest(layout=layout):
                midpoint = (FAMILIES[layout.family] - 1) / 2
                book = (np.arange(FAMILIES[layout.family]) - midpoint) * 2
                packet = encode(x, layout, book, normalization=.01 if layout.scale_bits < 8 else 1.)
                parsed = Encoded.from_bytes(packet.to_bytes())
                blocks = len(x) * math.ceil(x.shape[1] / layout.group)
                expect = math.ceil(blocks * layout.group * layout.word[1] / layout.word[0] / 8)
                self.assertEqual(len(parsed.payload), expect + math.ceil(layout.scale_bits * blocks / 8))
                np.testing.assert_array_equal(dequantize(parsed), dequantize(packet))
                for row in range(x.shape[0]):
                    for block in range(math.ceil(x.shape[1] / layout.group)):
                        region = slice(block * layout.group, (block + 1) * layout.group)
                        np.testing.assert_array_equal(decode_block(parsed, row, block), dequantize(packet)[row, region])
                with self.assertRaises(ValueError):
                    dequantize(Encoded.from_bytes(packet.to_bytes()[:-1]))

    def test_search_matches_independent_exhaustive_reference(self):
        rng = np.random.default_rng(1729)
        x = rng.normal(0, .025, size=(37, 16))
        w = rng.random(x.shape)
        book = np.array([-3, -1, 0, 2], dtype=float)
        table = scale_grid(Layout("mxi2", 16))
        codes, digits = solve(x, w, book, table, method="exact")
        square = ((x[:, None, :, None] - table[None, :, None, None] * book) ** 2)
        errors = np.sum(square.min(-1) * w[:, None, :], axis=-1)
        np.testing.assert_array_equal(codes, errors.argmin(-1))
        actual = (w * (x - table[codes, None] * book[digits]) ** 2).sum(-1)
        np.testing.assert_allclose(actual, errors.min(-1), atol=1e-14)
        reference = [exact_float(xs, ws, book) for xs, ws in zip(x, w)]
        for row, (base, assigned) in enumerate(reference):
            self.assertLessEqual(np.dot(w[row], (x[row] - base * book[assigned]) ** 2), actual[row] + 1e-14)

    def test_channel_and_tensor_scaling_and_per_row_books(self):
        x = np.array([[-6, -2, 2, 6], [-.5, 0, .5, 1.]], dtype=np.float32)
        book = [[-3, -1, 1, 3], [-1, 0, 1, 2]]
        channel = Layout("mxi2", 0, 0, external="channel")
        packet = encode(x, channel, book, book_group=1)
        np.testing.assert_array_equal(dequantize(packet), x)
        self.assertEqual(len(packet.payload), 10)
        tensor = Layout("mxi2", 0, 0)
        packet = encode(x[:1], tensor, book[0], normalization=2.)
        np.testing.assert_array_equal(dequantize(packet), x[:1])
        self.assertEqual(len(packet.payload), 1)
        self.assertIsNone(fields(packet)[-1])

    def test_archive_restores_shared_and_grouped_books(self):
        try:
            import torch
            from transformers import GPT2Config, GPT2LMHeadModel
        except ImportError:
            self.skipTest("model dependencies are unavailable")
        from benchmarks.model.checkpoint import load_model, pack
        from benchmarks.model.source import Snapshot

        with TemporaryDirectory(dir=Path.cwd()) as tmp:
            root = Path(tmp)
            config = GPT2Config(vocab_size=32, n_embd=24, n_layer=1, n_head=2, n_positions=16,
                                bos_token_id=0, eos_token_id=1)
            GPT2LMHeadModel(config).bfloat16().save_pretrained(root / "source")
            layout = Layout("mxi2", 16)

            def settings(name, tensor, _diagonal):
                levels = (-3, -1, 1, 3)
                if name == "transformer.wte.weight":
                    nrows = tensor.get_shape()[0]
                    return dict(layout=layout, levels=[levels, (-2, -1, 0, 1)] * (nrows // 16), book_group=8)
                return dict(layout=layout, levels=levels)

            with Snapshot(root / "source") as checkpoint:
                manifest = pack(checkpoint, root / "packed", codec="mxi2", scalar_settings=settings)
            self.assertEqual(manifest["scalar_metadata"]["bytes"], 4)
            self.assertEqual(manifest["scalar_metadata"]["inline_dictionary_bytes"], 16)
            model = load_model(root / "packed", "cpu", archive=True)
            self.assertIs(model.get_input_embeddings().weight, model.get_output_embeddings().weight)
            self.assertTrue(torch.isfinite(model(input_ids=torch.tensor([[0, 1, 2]])).logits).all())


if __name__ == "__main__":
    unittest.main()
