import json
import tempfile
import unittest
from pathlib import Path

from adaptive_restart.protocol import (PROMPT_SHA256, Protocol, derive_seed, load_prompt_template,
                                       probe_plan, user_prompt, valid_prefix)


class ProtocolTests(unittest.TestCase):
    def test_defaults_match_proposal_and_team(self):
        p = Protocol()
        self.assertEqual(p.model_name, "Qwen/Qwen3-14B")
        self.assertEqual((p.temperature, p.top_p, p.top_k), (0.6, 0.95, 20))
        self.assertEqual(p.budgets, (512, 1024, 2048, 4096, 8192))
        self.assertEqual(p.answer_prefix_text, "\n\nFinal answer:")

    def test_invalid_settings_rejected(self):
        for bad in (dict(budgets=(1024, 512)), dict(budgets=(700,)), dict(answer_reserve=600),
                    dict(probe_max_tokens=64), dict(force_text="Final answer:"),
                    dict(max_think_tokens=1000), dict(after_think_force_text="</think>x")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                Protocol(**bad)

    def test_hash_and_round_trip(self):
        p = Protocol()
        self.assertEqual(p.hash(), Protocol().hash())
        self.assertNotEqual(p.hash(), Protocol(top_k=10).hash())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "p.json"
            path.write_text(json.dumps(p.to_dict()))
            self.assertEqual(Protocol.from_json(path), p)
            path.write_text(json.dumps({"protocol": p.to_dict()}))   # a run manifest also works
            self.assertEqual(Protocol.from_json(path), p)
        with self.assertRaises(ValueError):
            Protocol.from_dict({**p.to_dict(), "surprise": 1})

    def test_prompt_template_is_the_team_prompt(self):
        template = load_prompt_template()
        self.assertEqual(PROMPT_SHA256, "e4a2d7a99940ae29e7e801f03c455946eac5c77689e745ab0631130aa72ffaa4")
        text = user_prompt(template, "What is 1+1?")
        self.assertTrue(text.startswith("Solve the following math problem step by step."))
        self.assertTrue(text.endswith("Problem:\nWhat is 1+1?"))
        self.assertIn('"Final answer:"', text)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prompt.txt"
            path.write_text("changed {question}")
            with self.assertRaises(ValueError):
                load_prompt_template(path)

    def test_seeds_are_stable_and_distinct(self):
        a = derive_seed(42, "think", "math500:10", 0)
        self.assertEqual(a, derive_seed(42, "think", "math500:10", 0))
        self.assertNotEqual(a, derive_seed(42, "think", "math500:10", 1))
        self.assertNotEqual(a, derive_seed(43, "think", "math500:10", 0))
        self.assertTrue(0 <= a < 2**31 - 1)

    def test_valid_prefix(self):
        self.assertTrue(valid_prefix(1000, True, 999))
        self.assertFalse(valid_prefix(1000, True, 1000))     # that token closed </think>
        self.assertTrue(valid_prefix(1000, False, 1000))
        self.assertFalse(valid_prefix(1000, False, 0))

    def test_probe_plan(self):
        p = Protocol(max_think_tokens=2048, budgets=(512, 1024, 2048))
        self.assertEqual(probe_plan(p, 2048, False), [
            (448, "exhaust"), (512, "grid"), (960, "exhaust"), (1024, "grid"),
            (1472, "exhaust"), (1536, "grid"), (1984, "exhaust"), (2048, "grid")])
        self.assertEqual(probe_plan(p, 1000, True), [
            (448, "exhaust"), (512, "grid"), (960, "exhaust"), (1000, "end")])
        self.assertEqual(probe_plan(p, 300, True), [(300, "end")])


if __name__ == "__main__":
    unittest.main()
