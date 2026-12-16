"""SGLangEngine without a server: request bodies, n > 1, logprob conversion, stop-token handling."""

import json
import math
import unittest
from unittest import mock

from adaptive_restart.engine import Request
from adaptive_restart.sglang_engine import SGLangEngine

THINK_START, THINK_END = 151667, 151668


def make_engine(batch=2):
    engine = SGLangEngine.__new__(SGLangEngine)        # no tokenizer download
    engine.url, engine.timeout = "http://127.0.0.1:1", 1.0
    engine.temperature, engine.top_p, engine.top_k = 0.6, 0.95, 20
    engine.batch, engine.workers, engine.seeded = batch, 2, False
    engine.think_start_id, engine.think_end_id = THINK_START, THINK_END
    engine.logprob_mode = "raw"
    engine.stats = {"requests": 0, "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0}
    return engine


def entry(lp, token):
    return [lp, token, None]


def output(ids, *, kind="length", matched=None, logprobs=None, tops=None):
    meta = {"finish_reason": {"type": kind, "matched": matched}, "prompt_tokens": 3,
            "cached_tokens": 2, "completion_tokens": len(ids)}
    if logprobs is not None:
        meta["output_token_logprobs"] = logprobs
        meta["output_top_logprobs"] = tops
    return {"output_ids": ids, "meta_info": meta}


class ConvertTest(unittest.TestCase):
    def test_logprobs_and_sorted_top(self):
        engine = make_engine()
        out = output([7, 8], logprobs=[entry(-0.1, 7), entry(-0.7, 8)],
                     tops=[[entry(-2.0, 9), entry(-0.1, 7)], [entry(-0.7, 8), entry(-0.9, 3)]])
        c = engine._convert(Request(context=(1,), max_tokens=4, seed=0, logprobs=5), out)
        self.assertEqual(c.token_ids, [7, 8])
        self.assertEqual(c.token_logprobs, [-0.1, -0.7])
        self.assertEqual(c.top_logprobs, [[-0.1, -2.0], [-0.7, -0.9]])
        self.assertEqual(c.finish_reason, "length")

    def test_stop_token_missing_from_ids_is_appended(self):
        engine = make_engine()
        out = output([7], kind="stop", matched=THINK_END, logprobs=[entry(-0.2, 7)], tops=[[entry(-0.2, 7)]])
        c = engine._convert(Request(context=(1,), max_tokens=4, seed=0, logprobs=5,
                                    stop_at_think_end=True), out)
        self.assertEqual(c.token_ids, [7, THINK_END])
        self.assertEqual(c.token_logprobs[0], -0.2)
        self.assertTrue(math.isnan(c.token_logprobs[1]))
        self.assertEqual(c.top_logprobs[1], [])
        self.assertEqual(c.finish_reason, "stop")

    def test_stop_token_in_ids_without_logprob(self):
        engine = make_engine()
        out = output([7, THINK_END], kind="stop", matched=THINK_END, logprobs=[entry(-0.2, 7)],
                     tops=[[entry(-0.2, 7)]])
        c = engine._convert(Request(context=(1,), max_tokens=4, seed=0, logprobs=5), out)
        self.assertEqual(c.token_ids, [7, THINK_END])
        self.assertEqual(len(c.token_logprobs), 2)
        self.assertTrue(math.isnan(c.token_logprobs[1]))

    def test_logprob_for_wrong_token_is_refused(self):
        engine = make_engine()
        out = output([7], logprobs=[entry(-0.2, 9)], tops=[[]])
        with self.assertRaises(RuntimeError):
            engine._convert(Request(context=(1,), max_tokens=4, seed=0, logprobs=5), out)

    def test_no_logprobs_requested(self):
        engine = make_engine()
        c = engine._convert(Request(context=(1,), max_tokens=4, seed=0), output([5, 6]))
        self.assertIsNone(c.token_logprobs)
        self.assertIsNone(c.top_logprobs)

    def test_string_stop_is_not_appended(self):
        engine = make_engine()
        c = engine._convert(Request(context=(1,), max_tokens=4, seed=0, stop=("\n",)),
                            output([5, 198], kind="stop", matched="\n"))
        self.assertEqual(c.token_ids, [5, 198])

    def test_too_many_tokens_is_refused(self):
        engine = make_engine()
        with self.assertRaises(RuntimeError):
            engine._convert(Request(context=(1,), max_tokens=1, seed=0), output([5, 6]))


class BodyAndBatchTest(unittest.TestCase):
    def test_body_asks_for_output_logprobs_only(self):
        engine = make_engine()
        body = engine._body([Request(context=(1, 2), max_tokens=8, seed=0, logprobs=5,
                                     stop_at_think_end=True),
                             Request(context=(3,), max_tokens=4, seed=1, stop=("\n",))])
        self.assertEqual(body["input_ids"], [[1, 2], [3]])
        self.assertEqual(body["return_logprob"], [True, False])
        self.assertEqual(body["top_logprobs_num"], [5, 0])
        self.assertEqual(body["logprob_start_len"], [-1, -1])
        self.assertEqual(body["sampling_params"][0]["stop_token_ids"], [THINK_END])
        self.assertEqual(body["sampling_params"][1]["stop"], ["\n"])
        self.assertNotIn("sampling_seed", body["sampling_params"][0])
        json.dumps(body)

    def test_body_without_logprobs_has_no_logprob_fields(self):
        body = make_engine()._body([Request(context=(1,), max_tokens=4, seed=0)])
        self.assertNotIn("return_logprob", body)

    def test_n_samples_are_expanded_and_regrouped(self):
        engine = make_engine(batch=2)
        sent = []

        def fake_post(chunk):
            sent.extend(chunk)
            return [output([r.context[0], r.seed]) for r in chunk]

        with mock.patch.object(engine, "_post", side_effect=fake_post):
            groups = engine.generate([Request(context=(10,), max_tokens=4, seed=100, n=3),
                                      Request(context=(20,), max_tokens=4, seed=200)])
        self.assertEqual([len(g) for g in groups], [3, 1])
        self.assertEqual(len(sent), 4)
        self.assertTrue(all(r.n == 1 for r in sent))
        self.assertEqual(sorted(c.token_ids[1] for c in groups[0]), [100, 101, 102])
        self.assertEqual([c.token_ids[0] for c in groups[0]], [10, 10, 10])
        self.assertEqual(groups[1][0].token_ids, [20, 200])
        self.assertEqual(engine.stats["requests"], 4)

    def test_wrong_number_of_outputs_is_refused(self):
        engine = make_engine(batch=4)
        with mock.patch.object(engine, "_post", return_value=[output([1])]):
            with self.assertRaises(RuntimeError):
                engine.generate([Request(context=(1,), max_tokens=4, seed=0, n=2)])


class CollectArgsTest(unittest.TestCase):
    def test_engine_flag(self):
        from adaptive_restart import collect_pat
        args = collect_pat.parse_args(["--split", "test", "--problems-file", "p.jsonl", "--output", "o",
                                       "--engine", "sglang", "--logprob-mode", "original"])
        self.assertEqual((args.engine, args.logprob_mode), ("sglang", "original"))
        self.assertEqual(collect_pat.parse_args(["--split", "test", "--problems-file", "p.jsonl",
                                                 "--output", "o"]).engine, "vllm")


if __name__ == "__main__":
    unittest.main()
