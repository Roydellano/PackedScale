import itertools
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.formats.codec import Encoded, dequantize, quantize
from src.formats.packing import pack_ternary, pack_words, unpack_words
from src.formats.quinary import canonicalize_zero_scales, convert_h28, quinary_block
from src.formats.second_gen import vector_fields
from src.quantization.vector_books import legacy_book


class V06FormatTests(unittest.TestCase):
    def test_h2_successor_uses_the_legacy_body_with_grouped_ratios(self):
        x = np.random.default_rng(1729).normal(size=(5, 49)) * .018
        ratios = np.array([2., 2., 4., 4., 1.5])
        packet = quantize(x, "mxt2-h2", ratio=ratios, ratio_group=2)
        old_reader = Encoded(packet.shape, "mxt-h2", packet.payload, ratio=packet.ratio,
                             per_channel=True, ratio_group=2)
        self.assertEqual(len(packet.payload), 5 * 2 * 10 + 3)
        np.testing.assert_array_equal(dequantize(Encoded.from_bytes(packet.to_bytes())), dequantize(old_reader))

    def test_da2_golden_trailers_and_all_modes(self):
        trits = np.ones((1, 40), dtype=np.int8)
        prefix = pack_ternary(trits).tobytes()
        cases = [
            (0, 12288, np.ones(40)),
            (1, 96 | 104 << 7, np.repeat([1., 2.], 20)),
            (2, 3 | 1 << 2 | 2 << 5 | 3 << 8 | 4 << 11, np.repeat([.125, .25, .5, 1.], 10)),
            (3, 48 | 0b01010101 << 6, np.tile(np.repeat([2., 1.], 5), 4)),
        ]
        for mode, body, expected in cases:
            with self.subTest(mode=mode):
                packet = Encoded((1, 40), "mxt2-da2", prefix + ((body << 2) | mode).to_bytes(2, "little"))
                np.testing.assert_array_equal(dequantize(Encoded.from_bytes(packet.to_bytes()))[0], expected)
        split = ((48 | 64) | 52 << 7) << 2 | 1
        packet = Encoded((1, 40), "mxt2-da2", prefix + split.to_bytes(2, "little"), profile="split")
        np.testing.assert_array_equal(dequantize(Encoded.from_bytes(packet.to_bytes()))[0], np.repeat([1., 2., 2., 2.], 10))

    def test_cb_indices_cross_byte_boundaries(self):
        indices = [0, 1, 255, 256, 511, 257, 2, 500]
        packed = sum(index << (9 * i) for i, index in enumerate(indices)).to_bytes(9, "little")
        actual, scales = vector_fields(packed + b"\x90", 1)
        self.assertEqual(actual.tolist(), [indices])
        self.assertEqual(scales.tolist(), [144])
        words = np.array([3124, 4001, 5], dtype=np.uint16)
        np.testing.assert_array_equal(unpack_words(pack_words(words, 12).tobytes(), 12, 3), words)

    def test_legacy_book_is_an_exact_h2_superset(self):
        book = legacy_book()
        legacy = set(itertools.product(range(-1, 2), repeat=5))
        legacy |= {tuple(2 * x for x in row) for row in legacy}
        vectors = {tuple(vector) for vector in book}
        self.assertEqual(len(legacy), 485)
        self.assertEqual(len(vectors), 512)
        self.assertTrue(legacy.issubset(vectors))
        rng = np.random.default_rng(553)
        x, w = rng.normal(size=(1, 43)) * .019, rng.uniform(.1, 3., size=43)
        first = quantize(x, "mxt-h2", method="exact", importance=w)
        second = quantize(x, "mxt2-h2-cb", method="exact", importance=w, vector_book=book)
        error = lambda packet: np.sum(w * (dequantize(Encoded.from_bytes(packet.to_bytes())) - x)**2)
        self.assertLessEqual(error(second), error(first) + 1e-12)

    def test_zero_padding_and_lossless_quinary_conversion(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=(3, 43)).astype(np.float32) * .023
        source = quantize(x, "mxt-h2.8", ratio=np.array([np.sqrt(8), np.sqrt(8), 1.5]), global_scale=.73, ratio_group=2)
        converted = convert_h28(Encoded.from_bytes(source.to_bytes()))
        target = Encoded.from_bytes(converted.to_bytes())
        self.assertEqual(len(source.payload) - len(target.payload), 6)
        np.testing.assert_array_equal(dequantize(source), dequantize(target))
        for name in ("mxq-2.4", "mxq-2.5", "mxq-2.6", "mxq-2.7"):
            packet = target if name == "mxq-2.6" else quantize(x, name, ratio=np.array([2., 2., 1.5]),
                                                               ratio_group=2, method="fast")
            width = len(quinary_block(packet, 0, 0))
            for row in range(len(x)):
                blocks = [quinary_block(packet, row, j) for j in range((x.shape[1]+width-1)//width)]
                np.testing.assert_array_equal(np.concatenate(blocks)[:x.shape[1]], dequantize(packet)[row])
                np.testing.assert_array_equal(np.concatenate(blocks)[x.shape[1]:], 0)
        corrupt = Encoded((1, 40), "mxq-2.6", bytes.fromhex("ff0f") + bytes(11))
        with self.assertRaisesRegex(ValueError, "base-five"):
            dequantize(corrupt)
        aliased = Encoded((1, 40), "mxq-2.6", bytes(13))
        normalized, count = canonicalize_zero_scales(aliased)
        self.assertEqual(count, 1)
        self.assertEqual(canonicalize_zero_scales(normalized)[1], 0)
        self.assertNotEqual(normalized.payload, aliased.payload)
        np.testing.assert_array_equal(dequantize(aliased), dequantize(normalized))
        h28_zero = Encoded((1, 40), "mxt-h2.8", bytes([242] * 8 + [0] + [255] * 5))
        self.assertEqual(convert_h28(h28_zero).payload, normalized.payload)

    def test_vector_book_archive_and_whole_tensor_overlay(self):
        from transformers import GPT2Config, GPT2LMHeadModel
        from benchmarks.model.checkpoint import pack, read_tensor
        from benchmarks.model.overlay import overlay
        from benchmarks.model.source import Snapshot
        from benchmarks.model.student_reconstruct import templates

        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            root = Path(tmp)
            model = GPT2LMHeadModel(GPT2Config(vocab_size=32, n_embd=15, n_layer=1, n_head=3, n_positions=16,
                                               bos_token_id=0, eos_token_id=1))
            model.bfloat16().save_pretrained(root / "source")
            with Snapshot(root / "source") as snapshot:
                manifest = pack(snapshot, root / "before", codec="mxt2-h2-cb")
            self.assertEqual(manifest["vector_metadata"]["bytes"], 512 * 5)
            entry = next(row for row in manifest["tensors"] if row["encoding"] == "mxt2-h2-cb")
            archived = templates(root / "before", entry)
            current = overlay(root / "before", root / "after", {}, whole_tensors={entry["name"]: (archived, "test")})
            self.assertEqual(manifest["vector_counts"], current["vector_counts"])
            updated = next(row for row in current["tensors"] if row["name"] == entry["name"])
            with (root / "before/weights.bin").open("rb") as a, (root / "after/weights.bin").open("rb") as b:
                self.assertTrue(read_tensor(a, entry).equal(read_tensor(b, updated)))

    def test_quinary_qat_forward_respects_serialized_scales(self):
        import torch
        from src.training.microscale import FixedBlockScales

        values = np.random.default_rng(19).normal(size=(5, 43)) * .02
        for name in ("mxq-2.6", "mxt2-h2-cb"):
            packet = quantize(values, name, ratio=np.sqrt(8), method="fast")
            state = FixedBlockScales([packet], "cpu")
            self.assertEqual(state.export()[0].payload, packet.payload)
            state.weight().square().mean().backward()
            self.assertTrue(torch.isfinite(state.scales.grad).all())
            with torch.no_grad():
                state.scales.add_(.075)
            updated = Encoded.from_bytes(state.export()[0].to_bytes())
            np.testing.assert_allclose(state.weight().detach().numpy(), dequantize(updated, dtype=np.float32),
                                       rtol=1e-6, atol=1e-8)


if __name__ == "__main__":
    unittest.main()
