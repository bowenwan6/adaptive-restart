import tempfile
import unittest
from pathlib import Path

from adaptive_restart.data import Problem
from adaptive_restart.fake import THINK_END, FakeEngine
from adaptive_restart.pat import (append_jsonl, check_forcing, collect, read_jsonl,
                                  repair_partial_tail, write_jsonl)
from adaptive_restart.protocol import Protocol, derive_seed, load_prompt_template, probe_plan

PROBLEMS = [
    Problem("t:0", "What is 6 times 7?", "42", "test", 0),
    Problem("t:1", "Compute one half.", "\\frac{1}{2}", "test", 1),
]


def run(protocol=None, **kwargs):
    protocol = protocol or Protocol(max_think_tokens=2048, budgets=(512, 1024, 2048))
    engine = FakeEngine(protocol, load_prompt_template(), {p.question: p.gold for p in PROBLEMS})
    trajs = collect(engine, PROBLEMS, protocol, log=lambda _: None, **kwargs)
    return protocol, engine, trajs


class CollectTests(unittest.TestCase):
    def test_every_trajectory_gets_its_planned_probes(self):
        protocol, engine, trajs = run(wave=3, probe_group=2)
        self.assertEqual(sorted(t.key for t in trajs), [(p.uid, j) for p in PROBLEMS for j in range(4)])
        self.assertTrue(any(t.ended for t in trajs) and any(not t.ended for t in trajs))
        for t in trajs:
            self.assertEqual([(p.position, p.kind) for p in t.probes],
                             probe_plan(protocol, t.think_len, t.ended))
            for probe in t.probes:
                expected = protocol.exhaust_probe_samples if probe.kind == "exhaust" else protocol.grid_probe_samples
                self.assertEqual(len(probe.samples), expected)
            self.assertEqual(t.ended, t.gen_ids[-1] == THINK_END)
            self.assertEqual(t.answer_ids is not None, t.ended)
            self.assertLessEqual(t.think_len, protocol.max_think_tokens)
            self.assertEqual(t.seed, derive_seed(protocol.base_seed, "think", t.uid, t.j))

    def test_probe_contexts_are_exact_token_prefixes(self):
        protocol, engine, trajs = run()
        force_ids, after_ids = check_forcing(engine, protocol)
        prompts = {p.uid: engine.prompt_ids(p.question) for p in PROBLEMS}
        by_seed = {r.seed: r for r in engine.calls}
        for t in trajs:
            for probe in t.probes:
                request = by_seed[derive_seed(protocol.base_seed, "probe", t.uid, t.j, probe.position, probe.kind)]
                if probe.kind == "end":
                    expected = prompts[t.uid] + t.gen_ids + after_ids
                else:
                    expected = prompts[t.uid] + t.gen_ids[:probe.position] + force_ids
                self.assertEqual(list(request.context), expected)
                self.assertEqual(request.max_tokens, protocol.probe_max_tokens)
                self.assertEqual(probe.forced_tokens, len(after_ids if probe.kind == "end" else force_ids))

    def test_thinking_requests_and_longest_prefix_first(self):
        protocol, engine, trajs = run()
        thinking = [r for r in engine.calls if r.stop_at_think_end]
        self.assertEqual(len(thinking), len(trajs))
        self.assertTrue(all(r.logprobs == protocol.thinking_logprobs for r in thinking))
        for t in trajs:
            seeds = {derive_seed(protocol.base_seed, "probe", t.uid, t.j, p.position, p.kind): p.position
                     for p in t.probes}
            order = [seeds[r.seed] for r in engine.calls if r.seed in seeds]
            self.assertEqual(order, sorted(order, reverse=True))

    def test_skip_resumes_without_regenerating(self):
        protocol, _, first = run()
        done = {first[0].key, first[1].key}
        _, engine, rest = run(skip=done)
        self.assertEqual(len(rest), len(first) - 2)
        self.assertFalse(done & {t.key for t in rest})

    def test_forcing_text_must_fit_the_reserve(self):
        protocol = Protocol(max_think_tokens=2048, budgets=(2048,), answer_reserve=60, probe_max_tokens=48)
        engine = FakeEngine(protocol, load_prompt_template(), {})
        with self.assertRaises(ValueError):          # 16 char tokens + 48 > 60
            check_forcing(engine, protocol)


class StorageTests(unittest.TestCase):
    def test_round_trip_and_partial_tail(self):
        _, _, trajs = run()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.jsonl"
            write_jsonl(path, trajs[:3])
            append_jsonl(path, trajs[3:])
            loaded = read_jsonl(path)
            self.assertEqual([t.to_json() for t in loaded], [t.to_json() for t in trajs])
            with path.open("a") as handle:
                handle.write('{"uid": "half a line')
            with self.assertRaises(ValueError):
                read_jsonl(path)
            self.assertEqual(len(read_jsonl(path, allow_partial_tail=True)), len(trajs))
            repair_partial_tail(path)
            self.assertEqual(len(read_jsonl(path)), len(trajs))


if __name__ == "__main__":
    unittest.main()
