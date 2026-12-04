"""CPU tests for the Restart action and its handoff to the shared policy (adaptive_restart.actions)."""

import copy
import json
import re
import unittest
import zlib

from adaptive_restart.actions import (
    ACTION_FORMAT, IM_END, THINK_END, THINK_START, ActionProtocol, run_action, state_id_for, validate_state,
)
from adaptive_restart.engine import Completion

EARLIER, NEW = 1600, 1700          # token of the earlier reasoning, token of the new reasoning


def word_ids(text):
    """Toy tokenizer: ``</think>`` is one token, every other word (with its leading space) is one.

    The restart note comes to 55 tokens, close to the 70 of the Qwen3 tokenizer.
    """
    ids = []
    for i, part in enumerate(text.split("</think>")):
        if i:
            ids.append(THINK_END)
        ids.extend(2000 + zlib.crc32(piece.encode()) % 100_000 for piece in re.findall(r"\s*\S+|\s+$", part))
    return ids


class ToyEngine:
    """This repository's engine surface. New reasoning of a seed-dependent length, then
    ``</think>``, an answer and ``<|im_end|>``, unless the token cap comes first."""

    def __init__(self, think_len=None):
        self.calls = []
        self.think_len = think_len

    def encode(self, text):
        return word_ids(text)

    def generate(self, requests):
        out = []
        for r in requests:
            self.calls.append(r)
            k = self.think_len or 100 + (r.seed * 37 + len(r.context)) % 300
            ids = [THINK_START] + [NEW] * (k - 2) + [THINK_END] + self.encode("Final answer: 5") + [IM_END]
            reason = "stop"
            if len(ids) > r.max_tokens:
                ids, reason = ids[:r.max_tokens], "length"
            out.append([Completion(ids, reason)])
        return out


class SharedPolicy:
    """Stands in for the shared policy: records its input and charges what it is told to."""

    def __init__(self, generated=40, inserted=2, answer="5"):
        self.calls = []
        self.generated, self.inserted, self.answer = generated, inserted, answer

    def __call__(self, state, backend, *, max_new_tokens, seed):
        self.calls.append({"state": copy.deepcopy(state), "backend": backend,
                           "max_new_tokens": max_new_tokens, "seed": seed})
        inserted = min(self.inserted, max_new_tokens)
        generated = min(self.generated, max_new_tokens - inserted)
        return {"status": "ok", "done": True, "final_answer": self.answer, "finish_reason": "answer_found",
                "delta_generated_tokens": generated, "delta_inserted_tokens": inserted,
                "delta_charged_tokens": generated + inserted,
                "total_charged_tokens": state["spent_tokens"] + generated + inserted,
                "traces": [{"phase": "finish", "text": "SECRET reasoning", "token_ids": [1, 2, 3]}],
                "latency_sec": 0.25}


def make_state(prefix_len=512, budget=4096, spent=None, prefix=None, **extra):
    prompt = [11, 12, 13, IM_END, 14, 15]          # ... user turn <|im_end|> assistant header
    prefix = prefix if prefix is not None else [THINK_START] + [EARLIER] * (prefix_len - 1)
    spent = len(prefix) if spent is None else spent
    return {"state_id": state_id_for(prompt, prefix, budget, spent), "problem_id": "p1",
            "prompt_ids": prompt, "prefix_ids": prefix, "total_budget": budget, "spent_tokens": spent,
            "question": "What is 2 + 3?", **extra}


def note_tokens(engine, protocol=ActionProtocol()):
    return len(engine.encode(protocol.restart_note_head)) + len(engine.encode(protocol.restart_note_tail))


class RestartTests(unittest.TestCase):
    def setUp(self):
        self.engine = ToyEngine()
        self.policy = SharedPolicy()

    def run_restart(self, state, seed=1, protocol=None, engine=None, policy=None):
        return run_action(engine or self.engine, state, protocol=protocol,
                          shared_policy=policy or self.policy, seed=seed)

    def handoff(self, i=0):
        return self.policy.calls[i]["state"]

    def test_delta_includes_the_note(self):
        # B = 4096, C = 1024, delta = 512: note + new reasoning = 512, the shared policy gets 2560.
        engine = ToyEngine(think_len=5000)                  # never stops before the cap
        o = self.run_restart(make_state(prefix_len=1024), engine=engine)
        note = note_tokens(engine)
        self.assertEqual(engine.calls[0].max_tokens, 512 - note)
        self.assertEqual((o["action_stage_inserted_tokens"], o["action_stage_generated_tokens"]),
                         (note, 512 - note))
        self.assertEqual(o["action_stage_charged_tokens"], 512)
        h = self.handoff()
        self.assertEqual((h["spent_tokens"], h["remaining_tokens"]), (1536, 2560))
        self.assertEqual(self.policy.calls[0]["max_new_tokens"], 2560)
        self.assertEqual(o["shared_policy_budget"], 2560)

    def test_stage_is_free_generation(self):
        # It stops at EOS, not at </think> and not by filling delta; the rest goes to the shared policy.
        o = self.run_restart(make_state(prefix_len=1024), seed=3)
        call = self.engine.calls[0]
        self.assertFalse(call.stop_at_think_end)
        stage = o["traces"][0]
        self.assertEqual((stage["phase"], stage["finish_reason"]), ("restart", "eos"))
        self.assertLess(o["action_stage_charged_tokens"], 512)
        self.assertEqual(self.policy.calls[0]["max_new_tokens"],
                         4096 - 1024 - o["action_stage_charged_tokens"])

    def test_handoff_is_prompt_plus_new_reasoning(self):
        state = make_state(prefix_len=300)
        o = self.run_restart(state, seed=2)
        self.assertIn(EARLIER, self.engine.calls[0].context)    # the stage saw the earlier attempt ...
        h = self.handoff()                                       # ... the shared policy does not
        self.assertEqual(h["prompt_ids"], state["prompt_ids"])
        answer = word_ids("Final answer: 5") + [IM_END]
        self.assertEqual(h["prefix_ids"][-len(answer):], answer)      # exactly the new tokens, no note
        self.assertEqual(set(h["prefix_ids"][:-len(answer)]), {THINK_START, NEW, THINK_END})
        self.assertEqual(h["prefix_ids"][0], THINK_START)
        spent = state["spent_tokens"] + o["action_stage_charged_tokens"]
        self.assertEqual(h["spent_tokens"], spent)
        self.assertEqual(h["remaining_tokens"], state["total_budget"] - spent)
        self.assertEqual(h["state_id"], state_id_for(state["prompt_ids"], h["prefix_ids"], 4096, spent))
        self.assertEqual(h["source_state_id"], state["state_id"])
        self.assertEqual((h["problem_id"], h["question"]), ("p1", "What is 2 + 3?"))
        self.assertEqual((h["finish_reason"], h["has_thinking_end"]), ("eos", True))
        self.assertEqual(len(h["prefix_ids"]), o["action_stage_generated_tokens"])
        self.assertFalse({"gold", "gold_answer", "answer", "correct"} & set(h))

    def test_same_backend_and_seeds(self):
        self.run_restart(make_state(), seed=7)
        self.assertIs(self.policy.calls[0]["backend"], self.engine)
        self.assertEqual((self.engine.calls[0].seed, self.policy.calls[0]["seed"]), (7, 8))
        self.run_restart(make_state(), seed=2**32 - 1)
        self.assertEqual(self.policy.calls[1]["seed"], 0)

    def test_result_has_answer_and_costs_only(self):
        state = make_state(prefix_len=700)
        o = self.run_restart(state, seed=4)
        p = self.policy.calls[0]
        self.assertEqual((o["status"], o["done"], o["final_answer"], o["finish_reason"]),
                         ("ok", True, "5", "answer_found"))
        self.assertTrue(o["shared_policy_called"])
        self.assertEqual(o["action_stage_reason"], "restarted")
        self.assertEqual(o["delta_generated_tokens"], o["action_stage_generated_tokens"] + 40)
        self.assertEqual(o["delta_inserted_tokens"], note_tokens(self.engine) + 2)
        self.assertEqual(o["delta_charged_tokens"], o["delta_generated_tokens"] + o["delta_inserted_tokens"])
        self.assertEqual(o["total_charged_tokens"], state["spent_tokens"] + o["delta_charged_tokens"])
        self.assertEqual(sum(t["delta_charged_tokens"] for t in o["traces"]), o["delta_charged_tokens"])
        self.assertEqual([t["phase"] for t in o["traces"]], ["restart", "shared_policy"])
        self.assertEqual(o["traces"][1]["max_new_tokens"], p["max_new_tokens"])
        self.assertGreaterEqual(o["latency_sec"], 0.25)
        self.assertEqual(o["format"], ACTION_FORMAT)
        text = json.dumps(o)
        self.assertNotIn("SECRET", text)                      # the shared policy's traces stay inside
        for key in ("token_ids", "prefix_ids", "prompt_ids", "final_text", "text", "intermediate"):
            self.assertNotIn(f'"{key}"', text)

    def test_budget_invariant(self):
        for prefix_len, budget, spent in ((512, 4096, None), (2048, 4096, None), (1024, 2048, 1700),
                                          (512, 1200, None), (3000, 3100, None), (100, 700, 690)):
            for mode in ("informed", "fresh"):
                for seed in range(4):
                    state = make_state(prefix_len, budget, spent)
                    o = self.run_restart(state, seed=seed, protocol=ActionProtocol(restart_mode=mode))
                    self.assertLessEqual(o["total_charged_tokens"], budget)
                    self.assertEqual(o["total_charged_tokens"], state["spent_tokens"] + o["delta_charged_tokens"])
                    self.assertEqual(o["delta_charged_tokens"],
                                     o["delta_generated_tokens"] + o["delta_inserted_tokens"])
                    self.assertLessEqual(o["action_stage_charged_tokens"], o["allocated_action_budget"])
                    self.assertLessEqual(o["allocated_action_budget"], 512)
                    self.assertGreaterEqual(self.policy.calls[-1]["max_new_tokens"], 1)

    def test_insufficient_stage_budget_skips_the_stage(self):
        state = make_state(prefix_len=1000, budget=1050)           # 50 left: less than the note
        o = self.run_restart(state)
        self.assertEqual(self.engine.calls, [])
        self.assertEqual(o["action_stage_reason"], "insufficient_stage_budget")
        self.assertEqual(o["allocated_action_budget"], 49)
        self.assertEqual(o["action_stage_charged_tokens"], 0)
        h = self.handoff()
        self.assertEqual((h["prefix_ids"], h["spent_tokens"], h["remaining_tokens"]),
                         (state["prefix_ids"], 1000, 50))
        self.assertEqual(h["finish_reason"], "length")
        self.assertEqual([t["phase"] for t in o["traces"]], ["shared_policy"])

    def test_no_budget_left(self):
        state = make_state(prefix_len=512, budget=512)
        o = self.run_restart(state)
        self.assertEqual((o["status"], o["done"], o["final_answer"], o["finish_reason"]),
                         ("infeasible", True, None, "budget_exhausted"))
        self.assertFalse(o["shared_policy_called"])
        self.assertEqual((self.engine.calls, self.policy.calls), ([], []))
        self.assertEqual((o["delta_charged_tokens"], o["total_charged_tokens"]), (0, 512))

    def test_shared_policy_contract(self):
        state = make_state()

        def returning(change):
            def policy(s, backend, *, max_new_tokens, seed):
                out = SharedPolicy()(s, backend, max_new_tokens=max_new_tokens, seed=seed)
                return change(out, s, max_new_tokens)
            return policy

        bad = {
            "not a mapping": lambda o, s, m: [o],
            "missing key": lambda o, s, m: {k: v for k, v in o.items() if k != "traces"},
            "costs do not add up": lambda o, s, m: {**o, "delta_charged_tokens": o["delta_charged_tokens"] + 1,
                                                     "total_charged_tokens": o["total_charged_tokens"] + 1},
            "over budget": lambda o, s, m: {**o, "delta_generated_tokens": m, "delta_charged_tokens": m + 2,
                                             "total_charged_tokens": s["spent_tokens"] + m + 2},
            "total misses earlier spend": lambda o, s, m: {**o, "total_charged_tokens": o["delta_charged_tokens"]},
            "ok but not done": lambda o, s, m: {**o, "done": False},
            "answer not text": lambda o, s, m: {**o, "final_answer": 5},
            "negative cost": lambda o, s, m: {**o, "delta_inserted_tokens": -1},
            "traces not a list": lambda o, s, m: {**o, "traces": None},
            "empty status": lambda o, s, m: {**o, "status": ""},
            "bad latency": lambda o, s, m: {**o, "latency_sec": float("nan")},
        }
        for name, change in bad.items():
            with self.subTest(name), self.assertRaises(ValueError):
                self.run_restart(state, policy=returning(change))

        def failing(s, backend, *, max_new_tokens, seed):
            raise RuntimeError("shared policy failed")
        with self.assertRaises(RuntimeError):
            self.run_restart(state, policy=failing)
        with self.assertRaises(ValueError):
            run_action(self.engine, state, shared_policy=None)
        # A result that is not done is fine when it says so; it is passed on.
        o = self.run_restart(state, policy=returning(lambda o, s, m: {**o, "status": "error", "done": False,
                                                                       "final_answer": None}))
        self.assertEqual((o["status"], o["done"], o["final_answer"]), ("error", False, None))

    def test_state_is_not_changed(self):
        state = make_state()
        before = copy.deepcopy(state)

        def meddling(s, backend, *, max_new_tokens, seed):
            out = SharedPolicy()(s, backend, max_new_tokens=max_new_tokens, seed=seed)
            s["prefix_ids"].clear()
            s["spent_tokens"] = 0
            return out
        self.run_restart(state, policy=meddling)
        self.assertEqual(state, before)

    def test_informed_context(self):
        state = make_state(prefix_len=300)
        o = self.run_restart(state)
        head = self.engine.encode(ActionProtocol().restart_note_head)
        ctx = list(self.engine.calls[0].context)
        self.assertEqual(ctx[:3], state["prompt_ids"][:3])
        self.assertEqual(ctx[3:3 + len(head)], head)                    # the note sits inside the user turn
        self.assertEqual(ctx[3 + len(head):3 + len(head) + 299], state["prefix_ids"][1:])
        self.assertNotIn(THINK_START, ctx)                               # <think> stripped from the copy
        self.assertEqual(ctx[-3:], state["prompt_ids"][-3:])             # <|im_end|> + assistant header
        stage = o["traces"][0]
        self.assertEqual((stage["mode"], stage["earlier_attempt_tokens"]), ("informed", 299))
        self.assertEqual(stage["delta_inserted_tokens"], note_tokens(self.engine))

    def test_fresh_mode(self):
        state = make_state(prefix_len=800)
        o = self.run_restart(state, protocol=ActionProtocol(restart_mode="fresh"))
        self.assertEqual(list(self.engine.calls[0].context), state["prompt_ids"])
        self.assertEqual(self.engine.calls[0].max_tokens, 512)
        self.assertEqual((o["action_stage_inserted_tokens"], o["traces"][0]["mode"]), (0, "fresh"))
        self.assertEqual(self.handoff()["spent_tokens"], 800 + o["action_stage_generated_tokens"])

    def test_ended_prefix_can_restart(self):
        state = make_state(prefix=[THINK_START, EARLIER, THINK_END, 1701, IM_END], spent=5)
        o = self.run_restart(state)
        self.assertEqual((o["status"], o["action_stage_reason"]), ("ok", "restarted"))
        ctx = list(self.engine.calls[0].context)
        self.assertEqual(ctx.count(IM_END), state["prompt_ids"].count(IM_END))
        self.assertNotIn(THINK_END, ctx)
        self.assertEqual(o["traces"][0]["earlier_attempt_tokens"], 2)

    def test_empty_earlier_attempt_is_fresh(self):
        for prefix in ([], [THINK_START]):
            self.engine.calls.clear()
            state = make_state(prefix=prefix)
            o = self.run_restart(state)
            self.assertEqual(list(self.engine.calls[0].context), state["prompt_ids"])
            self.assertEqual((o["traces"][0]["mode"], o["action_stage_inserted_tokens"]), ("fresh", 0))

    def test_protocol_as_mapping(self):
        state = make_state(prefix_len=1024)
        engine = ToyEngine(think_len=5000)
        o = run_action(engine, state, protocol={"delta": 300, "num_branches": 3}, shared_policy=self.policy)
        self.assertEqual((o["requested_action_budget"], o["action_stage_charged_tokens"]), (300, 300))
        o2 = run_action(ToyEngine(think_len=5000), state, protocol={"action_budget": 300},
                        shared_policy=self.policy)
        self.assertEqual(o2["protocol_hash"], o["protocol_hash"])
        self.assertNotEqual(o["protocol_hash"], ActionProtocol().hash())
        for bad in ({}, {"delta": 0}, {"delta": 300, "action_budget": 200}, {"delta": 300, "restart_mode": "x"},
                    {"delta": 300, "temperature": 0}, {"delta": 300, "top_k": 1.5}, [("delta", 300)]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                run_action(self.engine, state, protocol=bad, shared_policy=self.policy)

    def test_arguments(self):
        state = make_state()
        for kwargs in ({"action": "continue"}, {"seed": -1}, {"seed": 2**32}, {"seed": True}, {"seed": 1.0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                run_action(self.engine, state, shared_policy=self.policy, **kwargs)

    def test_state_validation(self):
        good = make_state()
        bad = {
            "missing field": {k: v for k, v in good.items() if k != "spent_tokens"},
            "gold": {**good, "gold": "5"},
            "empty state_id": {**good, "state_id": ""},
            "bool problem_id": {**good, "problem_id": True},
            "empty prompt": {**good, "prompt_ids": []},
            "negative token": {**good, "prefix_ids": [-1]},
            "spent below prefix": {**good, "spent_tokens": 3},
            "spent above budget": {**good, "spent_tokens": 5000},
            "remaining disagrees": {**good, "remaining_tokens": 1},
            "thinking end disagrees": {**good, "has_thinking_end": True},
        }
        validate_state(good)
        validate_state({**good, "remaining_tokens": 4096 - 512, "has_thinking_end": False})
        for name, state in bad.items():
            with self.subTest(name), self.assertRaises(ValueError):
                validate_state(state)
        with self.assertRaises(ValueError):
            validate_state({**good, "model_name": "other"}, {"model_name": "Qwen/Qwen3-14B"})

    def test_same_seed_same_result(self):
        state = make_state()
        a = run_action(ToyEngine(), state, shared_policy=SharedPolicy(), seed=5)
        b = run_action(ToyEngine(), state, shared_policy=SharedPolicy(), seed=5)
        a.pop("latency_sec"), b.pop("latency_sec")
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
