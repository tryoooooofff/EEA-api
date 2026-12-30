"""Unit tests for app.py's interleaved multi-round M0.1 pipeline (no ONNX weights needed).

Run:
  TOKENIZER_JSON=/path/to/tokenizer.json python -m unittest m01_pilot.test_interleave_backend -v
Requires: tokenizers, numpy, sympy (imports app for its pure Python helpers; onnxruntime/sentencepiece
must be importable because app.py imports them at module top level).
"""
import json
import os
import random
import unittest

import numpy as np
from tokenizers import Tokenizer

import app as A
from m01_pilot import gen_cot as gc
from m01_pilot import gen_cot_interleaved as gi


class ScriptedSession:
    """Plays back tokenized assistant responses per <|assistant|> turn for _m01_generate_tokens."""

    def __init__(self, tok, responses):
        self.tok = tok
        self.resp_ids = [tok.encode(r, add_special_tokens=False).ids for r in responses]
        self.end_id = int(tok.token_to_id("<|end|>"))
        self.assistant_id = int(tok.token_to_id("<|assistant|>"))
        self.vocab_size = tok.get_vocab_size()
        self.turn = 0
        self.prompts_seen = []

    def run(self, _, feed):
        ids = feed["input_ids"][0].tolist()
        a_pos = max(i for i, x in enumerate(ids) if x == self.assistant_id)
        gen_so_far = ids[a_pos + 1:]
        while len(self.prompts_seen) <= self.turn:
            self.prompts_seen.append(list(ids[:a_pos + 1]))
        if self.turn >= len(self.resp_ids) or len(gen_so_far) >= len(self.resp_ids[self.turn]):
            nxt = self.end_id
            self.turn += 1
        else:
            nxt = self.resp_ids[self.turn][len(gen_so_far)]
        logits = np.full((1, 1, self.vocab_size), -10.0, dtype=np.float32)
        logits[0, 0, nxt] = 20.0
        return [logits]


class TestInterleaveBackend(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok_path = os.environ.get("TOKENIZER_JSON")
        if not tok_path or not os.path.exists(tok_path):
            raise unittest.SkipTest("set TOKENIZER_JSON=/path/to/tokenizer.json to run backend tests")
        cls.tok = Tokenizer.from_file(tok_path)

    def _run_pipeline(self, question, responses, prompt_mode="interleave", cfg_overrides=None):
        orig_catalog = A.catalog
        orig_loaded, orig_active = A._loaded_model_id, A._active_model_id

        def fake_catalog():
            c = dict(orig_catalog())
            cfg = {"profile": "m01", "label": "test", "m01_prompt_mode": prompt_mode}
            if cfg_overrides:
                cfg.update(cfg_overrides)
            c["m01-test"] = cfg
            return c

        A.catalog = fake_catalog
        A._loaded_model_id = "m01-test"
        A._active_model_id = "m01-test"
        sess = ScriptedSession(self.tok, responses)
        events = []
        try:
            A._run_m01_pipeline(question, sess, self.tok, events.append, lambda: {"model": "m01-test"})
        finally:
            A.catalog = orig_catalog
            A._loaded_model_id, A._active_model_id = orig_loaded, orig_active
        A._stop_m01_worker()
        return sess, events

    def test_prompt_matches_generator(self):
        q = "测试题目"
        self.assertEqual(A._m01_user_text(q, mode="interleave"), gi.INTERLEAVE_TOOL_PROMPT.format(question=q))
        self.assertEqual(A._m01_user_text(q, mode="tool"), gc.TOOL_PROMPT.format(question=q))

    def test_stream_parser_random_chunks_never_mix_answer_into_code(self):
        cases = [
            ("思路: 先算周长\n```python\nprint(2*(12+8))\n```", "先算周长", "print(2*(12+8))"),
            ("思路: 都已算出\n答：40, 96", "都已算出", None),
            ("答：96", "", None),
        ]
        for text, want_th, want_code in cases:
            for seed in range(20):
                rng = random.Random(seed)
                p = A._M01StepStreamParser(
                    lambda: None, lambda s: None, lambda: None, lambda s: None,
                )
                got_th, got_code = [], []
                p.on_thought_delta = got_th.append
                p.on_code = got_code.append
                pos = 0
                while pos < len(text):
                    sz = rng.randint(1, 5)
                    p.feed(text[pos:pos + sz])
                    pos += sz
                p.flush()
                self.assertEqual("".join(got_th), want_th)
                code_str = "".join(got_code)
                if want_code:
                    self.assertIn(want_code, code_str)
                    self.assertNotIn("答：", code_str)
                else:
                    self.assertEqual(code_str, "")

    def test_three_step_chain_and_clean_closing(self):
        resps = [
            "思路: 先算长方形周长\n```python\nprint(2*(12+8))\n```",
            "思路: 周长40已算出，再算面积\n```python\nprint(12*8)\n```",
            "思路: 周长和面积都已算出，汇总打印\n```python\nprint(40, 96, sep=', ')\n```",
            "思路: 周长和面积都已得出\n答：40, 96",
        ]
        sess, evs = self._run_pipeline("长方形长12米宽8米，求周长和面积", resps)
        f = [e for e in evs if e["type"] == "final"][0]
        self.assertEqual(f["answer"], "40, 96")
        self.assertTrue(f["verified"])
        self.assertEqual(f["rounds"], 3)
        cs = [e for e in evs if e["type"] == "code_start"]
        self.assertEqual([e["round"] for e in cs], [1, 2, 3])
        crs = [e for e in evs if e["type"] == "code_result"]
        self.assertEqual([e["feedback"] for e in crs], ["输出: 40", "输出: 96", "输出: 40, 96"])
        code_deltas = "".join(e["text"] for e in evs if e["type"] == "delta")
        self.assertNotIn("答", code_deltas)
        self.assertNotIn("思路", code_deltas)
        p4 = self.tok.decode(sess.prompts_seen[3], skip_special_tokens=False)
        self.assertTrue(p4.startswith("<|user|>题目:"), p4[:40])
        self.assertTrue(p4.endswith("<|tool|>输出: 40, 96<|end|><|assistant|>"), p4[-60:])

    def test_single_step_and_budget_cap_and_error_repair(self):
        # Simple task on interleave prompt finishes in one tool step
        sess, evs = self._run_pipeline("周长是多少", [
            "思路: 直接算周长\n```python\nprint(2*(12+8))\n```",
            "答：40",
        ])
        f = [e for e in evs if e["type"] == "final"][0]
        self.assertEqual(f["answer"], "40")
        self.assertEqual(len([e for e in evs if e["type"] == "code_start"]), 1)

        # Error repair then answer
        _, evs2 = self._run_pipeline("报错修复", [
            "思路: 测试除零\n```python\nprint(1/0)\n```",
            "思路: 改为正常乘法\n```python\nprint(6*7)\n```",
            "答：42",
        ])
        f2 = [e for e in evs2 if e["type"] == "final"][0]
        self.assertEqual(f2["answer"], "42")
        self.assertTrue(f2["self_corrected"])

        # Runaway code generation capped; every opened code card gets a closing code_result
        runaway = [f"思路: 第{i}次\n```python\nprint({i}+1)\n```" for i in range(10)] + ["答：4"]
        sess3, evs3 = self._run_pipeline(
            "预算测试", runaway,
            cfg_overrides={"m01_max_tool_calls": 4, "m01_ctx_tokens": 512, "m01_step_max_new": 128},
        )
        cs3 = [e for e in evs3 if e["type"] == "code_start"]
        crs3 = [e for e in evs3 if e["type"] == "code_result"]
        self.assertEqual(len(cs3), len(crs3))
        self.assertEqual(len(crs3), 5)  # 4 executed + 1 budget notice
        for p in sess3.prompts_seen:
            self.assertLessEqual(len(p), 512)
            self.assertEqual(p[0], int(self.tok.token_to_id("<|user|>")))
            self.assertEqual(p[-1], int(self.tok.token_to_id("<|assistant|>")))


if __name__ == "__main__":
    unittest.main()
