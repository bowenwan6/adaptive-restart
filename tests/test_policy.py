import itertools
import unittest

import numpy as np

from adaptive_restart.policy import (ConfidenceStop, ForecastStop, NeverStop, OracleStop, Outcome,
                                     reforc_continue, replay, single_natural, summarize)

from tests.helpers import FORCED, SAMPLE_LEN, make_traj, small_protocol


class StubModel:
    horizons = (0, 512, 1024, 2048, 4096)

    def __init__(self, psi):
        self.psi = np.asarray(psi, float)

    def predict(self, X):
        return np.tile(self.psi, (len(X), 1))


class ReforcRuleTests(unittest.TestCase):
    H = (0, 512, 1024, 2048, 4096)

    def test_continue_only_when_some_extra_length_pays(self):
        rising = [0.2, 0.5, 0.6, 0.6, 0.6]
        self.assertTrue(reforc_continue(rising, self.H, 512, 2048, 0.0, 64))
        self.assertFalse(reforc_continue(rising, self.H, 512, 2048, 1e-3, 64))   # 0.5-0.512 < 0.2
        self.assertFalse(reforc_continue([0.7, 0.6, 0.6, 0.6, 0.6], self.H, 512, 2048, 0.0, 64))
        self.assertFalse(reforc_continue(rising, self.H, 1984, 2048, 0.0, 64))   # no room left

    def test_partial_room_is_interpolated(self):
        psi = [0.0, 0.0, 1.0, 1.0, 1.0]
        # room = 2048-64-1024 = 960: psi(960) interpolates to 0.875 > 0
        self.assertTrue(reforc_continue(psi, self.H, 1024, 2048, 0.0, 64))
        self.assertFalse(reforc_continue(psi, self.H, 1024, 2048, 1e-3, 64))


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.p = small_protocol()

    def test_fixed_rule_answers_at_the_budget_point(self):
        t = make_traj(self.p, think_len=4096, ended=False, correct_from=1500)
        out = replay(t, 2048, NeverStop(), self.p)
        self.assertEqual(out, Outcome(1.0, 1984 + FORCED + SAMPLE_LEN, 1984, "budget", 0))
        out = replay(t, 1024, NeverStop(), self.p)
        self.assertEqual((out.correct, out.stop_position, out.reason), (0.0, 960, "budget"))

    def test_oracle_stops_at_first_right_answer(self):
        t = make_traj(self.p, think_len=4096, ended=False, correct_from=1500)
        out = replay(t, 4096, OracleStop(), self.p)
        self.assertEqual(out, Outcome(1.0, 1536 + FORCED + SAMPLE_LEN, 1536, "policy_stop", 0))

    def test_natural_end_and_long_answer(self):
        t = make_traj(self.p, think_len=900, ended=True, correct_from=800, answer_len=100)
        self.assertEqual(replay(t, 2048, NeverStop(), self.p), Outcome(1.0, 1000, 900, "natural", 0))
        long = make_traj(self.p, think_len=1000, ended=True, correct_from=800, answer_len=1100)
        out = replay(long, 2048, NeverStop(), self.p)
        self.assertEqual((out.reason, out.tokens, out.correct), ("natural_forced", 1000 + 4 + SAMPLE_LEN, 1.0))

    def test_short_answer_mode_uses_the_end_probe(self):
        t = make_traj(self.p, think_len=900, ended=True, correct_from=800, answer_len=100,
                      answer_correct=False)
        self.assertEqual(replay(t, 2048, NeverStop(), self.p).reason, "natural")
        out = replay(t, 2048, NeverStop(), self.p, answer_mode="short")
        self.assertEqual((out.reason, out.tokens, out.correct), ("natural_forced", 900 + 4 + SAMPLE_LEN, 1.0))
        with self.assertRaises(ValueError):
            replay(t, 2048, NeverStop(), self.p, answer_mode="essay")

    def test_probing_rule_pays_and_keeps_room(self):
        t = make_traj(self.p, think_len=4096, ended=False, correct_from=10**9, logprob=-5.0)
        out = replay(t, 2048, ConfidenceStop(self.p, min_prob=0.99), self.p)
        cost = FORCED + SAMPLE_LEN
        # probes at 512 and 1024 are paid; at 1536 the budget point no longer fits -> answer now
        self.assertEqual(out, Outcome(0.0, 1536 + 2 * cost + cost, 1536, "budget", 2 * cost))

    def test_forecast_rule(self):
        t = make_traj(self.p, think_len=4096, ended=False, correct_from=1000)
        go_on = ForecastStop(StubModel([0.2, 0.5, 0.6, 0.6, 0.6]), 0.0, self.p)
        stop = ForecastStop(StubModel([0.2, 0.5, 0.6, 0.6, 0.6]), 1e-3, self.p)
        self.assertEqual(replay(t, 1024, stop, self.p).reason, "policy_stop")
        self.assertEqual(replay(t, 1024, go_on, self.p).stop_position, 960)

    def test_tokens_never_exceed_the_budget(self):
        rules = [NeverStop(), OracleStop(), ConfidenceStop(self.p, 0.5), ConfidenceStop(self.p, 0.99, stable=2),
                 ForecastStop(StubModel([0.1, 0.3, 0.5, 0.7, 0.9]), 1e-4, self.p)]
        trajs = [make_traj(self.p, think_len=n, ended=e, correct_from=c, answer_len=a)
                 for n, e, c, a in itertools.product((300, 900, 1500, 2600, 4096), (True, False),
                                                     (400, 1600, 10**9), (20, 900))]
        for t, rule, budget in itertools.product(trajs, rules, self.p.budgets):
            out = replay(t, budget, rule, self.p)
            self.assertLessEqual(out.tokens, budget, (t.think_len, t.ended, rule.name, budget))

    def test_single_natural_and_summary(self):
        done = make_traj(self.p, think_len=900, ended=True, correct_from=0, answer_len=100)
        cut = make_traj(self.p, think_len=4096, ended=False, correct_from=0)
        self.assertEqual(single_natural(done, 1024).reason, "natural")
        self.assertEqual(single_natural(done, 512).reason, "abstain")
        self.assertEqual(single_natural(cut, 2048), Outcome(0.0, 2048, 4096, "abstain"))
        s = summarize({"a": [Outcome(1.0, 10, 0, "natural"), Outcome(0.0, 30, 0, "abstain")],
                       "b": [Outcome(1.0, 20, 0, "budget")]})
        self.assertAlmostEqual(s["accuracy"], 0.75)       # mean of problem means (0.5, 1.0)
        self.assertAlmostEqual(s["answer_coverage"], 2 / 3)
        self.assertAlmostEqual(s["mean_tokens"], 20.0)


if __name__ == "__main__":
    unittest.main()
