import unittest

from adaptive_restart.policy import replay, NeverStop
from adaptive_restart.restart import (RESTART_ACTION_SEED_OFFSET, RESTART_FINISH_SEED_OFFSET,
                                      fresh_outcome, restart_from_state, restart_value_rows,
                                      summarize_restart)
from adaptive_restart.team import BF, find_repo

from tests.helpers import make_traj, small_protocol


class PatRestartLabelTests(unittest.TestCase):
    def setUp(self):
        self.p = small_protocol(budgets=(1024, 2048))
        self.trajs = [
            make_traj(self.p, think_len=4096, ended=False, correct_from=10**9, j=0),  # never right
            make_traj(self.p, think_len=900, ended=True, correct_from=800, j=1),      # solves early
            make_traj(self.p, think_len=1500, ended=True, correct_from=1200, j=2),
        ]

    def test_restart_uses_only_the_other_trajectories(self):
        rows = [r for r in restart_value_rows(self.trajs, self.p, finish="forced")
                if r["j"] == 0 and r["budget"] == 2048]
        self.assertEqual([r["position"] for r in rows], [512, 1024, 1536])
        by_pos = {r["position"]: r for r in rows}
        self.assertEqual(by_pos[512]["q_continue"], 0.0)
        # fresh budget 1536: j1 answers naturally (right), j2 is forced at 1472 (right)
        self.assertEqual(by_pos[512]["q_restart"], 1.0)
        # fresh budget 512: both are forced at 448 (< 800 and < 1200) -> wrong
        self.assertEqual(by_pos[1536]["q_restart"], 0.0)
        for r in rows:
            expected = sum(fresh_outcome(o, 2048 - r["position"], self.p).correct for o in self.trajs[1:]) / 2
            self.assertEqual(r["q_restart"], expected)
            self.assertEqual(r["n_restart_samples"], 2)

    def test_continue_label_is_the_trace_at_the_full_budget(self):
        rows = restart_value_rows(self.trajs, self.p, finish="natural")
        for r in rows:
            t = self.trajs[r["j"]]
            self.assertEqual(r["q_continue"], fresh_outcome(t, r["budget"], self.p, "natural").correct)
        summary = summarize_restart(rows)
        self.assertEqual([s["budget"] for s in summary], [1024, 2048])
        self.assertEqual(replay(self.trajs[1], 2048, NeverStop(), self.p).reason, "natural")


class FakeBFBackend:
    """The budget-forcing Backend protocol (budget_forcing/sllm_exp/methods.py), toy behaviour."""
    think_start_id, think_end_id, eos_ids = 151667, 151668, {151645}

    def __init__(self, chunk_cls):
        self.Chunk, self.calls = chunk_cls, []

    def encode(self, text):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join("</think>" if i == self.think_end_id else chr(i) if i < 0x110000 else "?" for i in ids)

    def decode_clean(self, ids):
        return "".join(chr(i) for i in ids if i < 1000)

    def generate(self, prefix, limit, seed, stop_on_think_end=False):
        self.calls.append((list(prefix), limit, seed, stop_on_think_end))
        if stop_on_think_end:                       # collecting the shared state: run out of budget
            return self.Chunk([self.think_start_id] + [ord("a")] * (limit - 1), "length", 0.5)
        if limit <= 6:                              # restart action: a few thinking tokens
            return self.Chunk([self.think_start_id] + [ord("b")] * (limit - 1), "length", 0.1)
        ids = [ord("c"), self.think_end_id] + [ord(c) for c in "Final answer: 4"] + [151645]
        return self.Chunk(ids[:limit], "eos" if len(ids) <= limit else "length", 0.2)


@unittest.skipUnless(find_repo(BF), "budget_forcing checkout not found (set BF_REPO)")
class TeamInterfaceTests(unittest.TestCase):
    def setUp(self):
        from adaptive_restart.team import import_bf_methods
        self.m = import_bf_methods()
        from sllm_exp.backend import Chunk
        self.backend = FakeBFBackend(Chunk)
        self.prompt = [11, 12, 13]
        self.state = self.m.collect_reasoning_state(self.backend, self.prompt, prefix_tokens=8, seed=42)

    def test_restart_matches_continue_interface(self):
        results = restart_from_state(self.backend, self.state, budget=40, action_tokens=6, seed=42, k=2)
        self.assertEqual(len(results), 2)
        prefix = self.state["prefix_ids"]
        calls = self.backend.calls[1:]                       # calls[0] built the state
        for r, result in enumerate(results):
            action, finish = calls[2 * r], calls[2 * r + 1]
            self.assertEqual(action[0], self.prompt)          # the prefix is discarded
            self.assertEqual(action[2], 42 + RESTART_ACTION_SEED_OFFSET + r)
            new_action = [self.backend.think_start_id] + [ord("b")] * 5
            self.assertEqual(finish[0], self.prompt + new_action)
            self.assertEqual(finish[1], 40 - len(prefix) - len(new_action))
            self.assertEqual(finish[2], 42 + RESTART_FINISH_SEED_OFFSET + r)
            self.assertIsInstance(result, self.m.Result)
            self.assertEqual(result.charged_tokens, len(prefix) + len(result.output_ids))
            self.assertLessEqual(result.charged_tokens, 40)
            self.assertEqual(result.output_ids[:len(new_action)], new_action)
            self.assertEqual(result.final_text, "Final answer: 4")
            self.assertEqual(result.finish_reason, "restart/eos")
            self.assertEqual([e["phase"] for e in result.events],
                             ["discarded_prefix", "restart_action", "common_finish"])
            self.assertEqual(result.events[0]["generated_ids"], prefix)
        cont = self.m.continue_from_state(self.backend, self.state, 40, 6, 42, k=1)[0]
        self.assertEqual(set(vars(cont)), set(vars(results[0])))

    def test_rejections_follow_continue(self):
        with self.assertRaises(ValueError):
            restart_from_state(self.backend, self.state, budget=40, action_tokens=40, seed=1)
        tampered = dict(self.state, prefix_ids=self.state["prefix_ids"][:-1])
        with self.assertRaises(ValueError):
            restart_from_state(self.backend, tampered, budget=40, action_tokens=6, seed=1)
        finished = dict(self.state)
        finished.update(prefix_reason="think_end", eligible_for_counterfactual=False,
                        state_sha256=self.m._state_hash(self.state["prompt_ids"], self.state["prefix_ids"],
                                                        "think_end"))
        self.assertEqual(restart_from_state(self.backend, finished, 40, 6, 1), [])


if __name__ == "__main__":
    unittest.main()
