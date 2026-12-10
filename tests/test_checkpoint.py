from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


class CheckpointTests(unittest.TestCase):
    def test_standalone_archive_loads_tied_weights(self):
        try:
            import torch
            from transformers import GPT2Config, GPT2LMHeadModel
        except ImportError:
            self.skipTest("model dependencies are unavailable")

        from benchmarks.model.checkpoint import load_model, pack, storage_report
        from benchmarks.model.source import Snapshot
        from src.calibration.diagonal import diagonal_statistics

        with TemporaryDirectory(dir=Path.cwd()) as tmp:
            root = Path(tmp)
            config = GPT2Config(vocab_size=32, n_embd=40, n_layer=1, n_head=2,
                                n_positions=16, bos_token_id=0, eos_token_id=1)
            source = GPT2LMHeadModel(config).bfloat16().eval()
            source.save_pretrained(root / "source")
            moments, samples = diagonal_statistics(source, [[4, 9, 2]])
            self.assertEqual(samples, 1)
            self.assertIn("transformer.wte.weight", moments)
            with Snapshot(root / "source") as checkpoint:
                manifest = pack(checkpoint, root / "packed", codec="mxt-h2", calibration=moments)
            self.assertEqual(manifest["objective"], "activation-diagonal")
            restored = load_model(root / "packed", "cpu", archive=True)
            self.assertIs(restored.get_input_embeddings().weight, restored.get_output_embeddings().weight)
            self.assertFalse(restored.get_input_embeddings().weight.is_meta)
            self.assertEqual(restored(input_ids=torch.tensor([[4, 9, 2]])).logits.shape, (1, 3, 32))
            report = storage_report(root / "packed")
            self.assertLess(0, report["coverage"])
            self.assertLess(report["coverage"], 1)


if __name__ == "__main__":
    unittest.main()
