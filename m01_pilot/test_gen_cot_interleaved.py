"""Self-contained unit tests for the interleaved CoT data generator.

Run with project deps installed (tokenizers, sympy, numpy):
  python -m unittest m01_pilot.test_gen_cot_interleaved -v
Optionally set TOKENIZER_JSON=/path/to/tokenizer.json to also run tokenizer/packing tests.
"""
import os
import random
import tempfile
import unittest

from m01_pilot import gen_cot_interleaved as gi
from m01_pilot.common import answers_equal, encode_conversation


class TestInterleavedGenerator(unittest.TestCase):
    def test_every_family_grounded_and_oracle_verified(self):
        # Force-execute 30 train + 20 heldout samples per family through the real sandbox.
        for fi, fn in enumerate(gi._FAMILY_FUNCS):
            for j in range(50):
                held = j >= 30
                seed = 13579 + fi * 1000 + j
                segs, meta = gi._assemble_interleaved(seed, random.Random(seed), heldout=held, force_family_idx=fi)
                self.assertTrue(answers_equal(segs[-1][1], meta["gold"]), meta)
                ok_bodies = [t[len("输出: "):] for r, t in segs if r == "tool" and t.startswith("输出: ")]
                self.assertEqual(ok_bodies[-1], meta["gold"])
                self.assertGreaterEqual(meta["n_steps"], 2)
                roles = [r for r, _ in segs]
                self.assertEqual(roles[0], "user")
                self.assertEqual(roles[-1], "assistant")

    def test_mixture_respects_single_ratio_and_zero_heldout_leakage(self):
        n = 300
        singles = 0
        for i in range(n):
            segs, meta = gi.build_interleaved_conversation(246800 + i * 13, single_ratio=0.4)
            self.assertFalse(meta.get("heldout", False), "heldout phrasing leaked into training mixture")
            if meta["mode"] == "single":
                singles += 1
                tools = [t for r, t in segs if r == "tool"]
                # single-step samples never chain multi-step computation (at most repair retry)
                self.assertLessEqual(len(tools), 2)
                self.assertIn("答：", segs[-1][1])
                self.assertTrue(answers_equal(segs[-1][1], meta["gold"]))
        self.assertTrue(70 <= singles <= 190, f"unexpected single count {singles}/{n}")

    def test_tokenizer_and_packing_small(self):
        tok_path = os.environ.get("TOKENIZER_JSON")
        if not tok_path or not os.path.exists(tok_path):
            self.skipTest("set TOKENIZER_JSON to run tokenizer/packing test")
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(tok_path)
        for i in range(200):
            segs, meta = gi.build_interleaved_conversation(112233 + i * 17, single_ratio=0.35)
            enc = encode_conversation(tok, segs, max_len=1024)
            self.assertIsNotNone(enc)
            self.assertLessEqual(len(enc[0]), 1024)
        with tempfile.TemporaryDirectory() as tmp:
            m = gi.generate_interleaved_dataset(tmp, tok_path, target_tokens=60_000, seq_len=1024, num_workers=2)
            self.assertEqual(m["data_version"], gi.DATA_VERSION_INTERLEAVE)
            self.assertGreaterEqual(m["num_blocks"], 50)
            self.assertEqual(m["stats"]["heldout"], 0)
            self.assertTrue(os.path.exists(os.path.join(tmp, "cot_interleaved_samples.json")))


if __name__ == "__main__":
    unittest.main()
