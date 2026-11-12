"""CPU tests for Chen's action module (adaptive_restart.actions)."""

import copy
import unittest

from adaptive_restart.actions import (
    IM_END, THINK_END, THINK_START, ActionProtocol, Job, run_action, run_actions, state_id_for,
)
from adaptive_restart.engine import Completion


class ToyEngine:
    """Thinks for a seed-dependent length, then answers 'Final answer: 5' and EOS."""

    def __init__(self):
        self.calls = []

    def encode(self, text):
        ids, i = [], 0
        while i < len(text):
            if text.startswith("</think>", i):
                ids.append(THINK_END)
                i += len("</think>")
            else:
                ids.append(1000 + ord(text[i]))
                i += 1
        return ids

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(t - 1000) for t in ids if t >= 1000)

    def generate(self, requests):
        out = []
        for r in requests:
            self.calls.append(r)
            if r.stop_at_think_end:
                k = 200 + (r.seed * 7 + len(r.context)) % 900
                if k < r.max_tokens:
                    ids, reason = [1500] * (k - 1) + [THINK_END], "stop"
                else:
                    ids, reason = [1500] * r.max_tokens, "length"
            else:
                ids = self.encode("Final answer: 5") + [IM_END]
                reason = "stop"
                if len(ids) > r.max_tokens:
                    ids, reason = ids[:r.max_tokens], "length"
            out.append([Completion(ids, reason)])
        return out


def make_state(prefix_len=512, budget=4096, spent=None, prefix=None):
    prompt = [11, 12, 13, IM_END, 14, 15]          # ... user turn <|im_end|> assistant header
    prefix = prefix if prefix is not None else [THINK_START] + [1600] * (prefix_len - 1)
    spent = len(prefix) if spent is None else spent
    return {"state_id": state_id_for(prompt, prefix, budget, spent), "problem_id": "p1",
            "prompt_ids": prompt, "prefix_ids": prefix, "total_budget": budget, "spent_tokens": spent}


class ActionTests(unittest.TestCase):
    def setUp(self):
        self.engine = ToyEngine()
        self.protocol = ActionProtocol()

    def run_all(self, state, seeds=range(6)):
        jobs = [Job(state, a, s, ("answer_now",) if a == "stop" else ("answer_now", "think_to_budget"))
                for a in ("continue", "restart", "stop") for s in seeds]
        return run_actions(self.engine, self.protocol, jobs)

    def test_budget_invariant_and_no_gold(self):
        for prefix_len, budget, spent in ((512, 4096, None), (2048, 4096, None), (1024, 2048, 1700),
                                          (512, 1200, None)):
            state = make_state(prefix_len, budget, spent)
            for o in self.run_all(state):
                self.assertLessEqual(o["total_charged_tokens"], budget)
                self.assertEqual(o["total_charged_tokens"], state["spent_tokens"] + o["delta_charged_tokens"])
                self.assertEqual(o["delta_charged_tokens"],
                                 o["delta_generated_tokens"] + o["delta_inserted_tokens"])
                self.assertFalse({"gold", "correct", "gold_answer"} & set(o))
                charged = sum(len(t["token_ids"]) for t in o["traces"] if t.get("charged"))
                self.assertEqual(charged, o["delta_charged_tokens"])

    def test_state_is_not_changed(self):
        state = make_state()
        before = copy.deepcopy(state)
        self.run_all(state)
        self.assertEqual(state, before)

    def test_informed_restart_shows_earlier_attempt_and_charges_note(self):
        state = make_state(prefix_len=300)
        o = run_action(self.engine, state, "restart", self.protocol, seed=1)
        first = self.engine.calls[0]
        note = self.engine.encode(self.protocol.restart_note_head)
        ctx = list(first.context)
        self.assertEqual(ctx[:3], state["prompt_ids"][:3])
        self.assertEqual(ctx[3:3 + len(note)], note)                      # note sits inside the user turn
        self.assertIn(state["prefix_ids"][1:], [ctx[3 + len(note):3 + len(note) + 299]])
        self.assertNotIn(THINK_START, ctx)                                 # <think> stripped from the copy
        self.assertEqual(ctx[-3:], state["prompt_ids"][-3:])               # <|im_end|> + assistant header
        restart_note = [t for t in o["traces"] if t["phase"] == "restart_note"][0]
        self.assertEqual(restart_note["reused_prefix_tokens"], 299)
        self.assertGreaterEqual(o["delta_inserted_tokens"], len(note))

    def test_fresh_restart_uses_prompt_only(self):
        state = make_state()
        run_action(self.engine, state, "restart", ActionProtocol(restart_mode="fresh"), seed=1)
        self.assertEqual(list(self.engine.calls[0].context), state["prompt_ids"])

    def test_continue_starts_from_prefix_and_stop_answers_now(self):
        state = make_state()
        run_action(self.engine, state, "continue", self.protocol, seed=2)
        self.assertEqual(list(self.engine.calls[0].context), state["prompt_ids"] + state["prefix_ids"])
        self.engine.calls.clear()
        o = run_action(self.engine, state, "stop", self.protocol, seed=2)
        self.assertEqual(len(self.engine.calls), 1)
        self.assertFalse(self.engine.calls[0].stop_at_think_end)
        self.assertEqual(o["delta_inserted_tokens"], len(self.engine.encode(self.protocol.force_text)))
        self.assertEqual(o["finish_reason"], "forced_answer")
        self.assertIsNone(o["intermediate"])

    def test_ended_prefix(self):
        ended = make_state(prefix=[THINK_START, 1600, THINK_END, 1700, IM_END], spent=5)
        self.assertEqual(run_action(self.engine, ended, "continue", self.protocol, 0)["status"], "infeasible")
        self.assertEqual(run_action(self.engine, ended, "restart", self.protocol, 0)["status"], "ok")

    def test_insufficient_budget_is_infeasible(self):
        state = make_state(prefix_len=512, budget=1000)
        o = run_action(self.engine, state, "continue", self.protocol, 0)
        self.assertEqual((o["status"], o["delta_charged_tokens"]), ("infeasible", 0))

    def test_think_to_budget_shares_action_tokens(self):
        state = make_state(prefix_len=512, budget=4096)
        outs = run_actions(self.engine, self.protocol, [Job(state, "continue", 3)])
        now, full = outs
        a_now = [t for t in now["traces"] if t["phase"] == "action"][0]["token_ids"]
        a_full = [t for t in full["traces"] if t["phase"] == "action"][0]["token_ids"]
        self.assertEqual(a_now, a_full)
        self.assertGreaterEqual(full["delta_generated_tokens"], now["delta_generated_tokens"])
        self.assertNotEqual(now["outcome_id"], full["outcome_id"])

    def test_deterministic_ids(self):
        state = make_state()
        a = run_action(ToyEngine(), state, "continue", self.protocol, 5)
        b = run_action(ToyEngine(), state, "continue", self.protocol, 5)
        self.assertEqual(a, b)

    def test_restart_finish_sees_prompt_and_new_reasoning_only(self):
        # The earlier attempt (token 1600) steers the action phase only. Every
        # finish call (think_to_budget and answer) runs from P + new reasoning.
        state = make_state(prefix_len=300)
        prompt = state["prompt_ids"]
        outs = run_actions(self.engine, self.protocol, [Job(state, "restart", s) for s in range(6)])
        action_calls = [c for c in self.engine.calls if 1600 in c.context]
        finish_calls = [c for c in self.engine.calls if 1600 not in c.context]
        self.assertEqual(len(action_calls), 6)
        self.assertTrue(all(c.stop_at_think_end for c in action_calls))
        self.assertTrue(any(c.stop_at_think_end for c in finish_calls))       # some thinking was extended
        self.assertTrue(any(not c.stop_at_think_end for c in finish_calls))   # and answers were sampled
        for c in finish_calls:
            self.assertEqual(list(c.context[:len(prompt)]), prompt)
        answer_contexts = [list(c.context) for c in finish_calls if not c.stop_at_think_end]
        for o in outs:
            seg = {t["phase"]: t for t in o["traces"]}
            self.assertFalse(seg["restart_note"]["kept_for_finish"])
            think = seg["action"]["token_ids"]
            if o["finish"] == "think_to_budget":
                think = think + seg.get("think_to_budget", {}).get("token_ids", [])
            if "answer" in seg:
                expected = prompt + think + seg.get("forced_insert", {}).get("token_ids", [])
                self.assertIn(expected, answer_contexts)
                self.assertEqual(seg["answer"]["input_len"], len(expected))
            self.assertEqual(o["intermediate"]["prompt_len"], len(prompt))
            self.assertEqual(o["intermediate"]["prefix_len"], len(seg["action"]["token_ids"]))
            self.assertLessEqual(o["total_charged_tokens"], state["total_budget"])

    def test_keep_earlier_flag_restores_the_old_finish(self):
        state = make_state(prefix_len=300)
        protocol = ActionProtocol(restart_finish_keeps_earlier=True)
        o = run_action(self.engine, state, "restart", protocol, seed=1)
        action_context = list(self.engine.calls[0].context)
        answer_call = [c for c in self.engine.calls if not c.stop_at_think_end][0]
        self.assertEqual(list(answer_call.context[:len(action_context)]), action_context)
        self.assertTrue([t for t in o["traces"] if t["phase"] == "restart_note"][0]["kept_for_finish"])
        self.assertNotEqual(protocol.hash(), ActionProtocol().hash())

    def test_continue_finish_keeps_its_prefix(self):
        state = make_state()
        run_action(self.engine, state, "continue", self.protocol, seed=4, finish="think_to_budget")
        for c in self.engine.calls:
            self.assertEqual(list(c.context[:len(state["prompt_ids"]) + len(state["prefix_ids"])]),
                             state["prompt_ids"] + state["prefix_ids"])


if __name__ == "__main__":
    unittest.main()
