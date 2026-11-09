import csv
import importlib.util
import json
import unittest

from adaptive_restart.scoring import ExactScorer, TeamScorer
from adaptive_restart.team import SC, find_repo

SC_ROOT = find_repo(SC)
HAVE_TEAM_SCORER = SC_ROOT is not None and importlib.util.find_spec("math_verify") is not None
SINGLE_V4 = ("results/baselines/single_sc/benchmark/math500_thinking_start10_n1_t2048_seed42_"
             "20261026T124427Z_223dff49_rescored_62d8b7d9_rescored_7e9a009c.csv")


class ExactScorerTests(unittest.TestCase):
    def test_test_only_scorer(self):
        s = ExactScorer()
        self.assertTrue(s.grade("42", "\n\nFinal answer: 42", "").correct)
        self.assertFalse(s.grade("42", "\n\nFinal answer:", "").correct)
        self.assertIsNone(s.grade("42", "\n\nFinal answer:", "").extracted)


@unittest.skipUnless(HAVE_TEAM_SCORER, "self_consistency checkout or math-verify not available")
class TeamScorerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scorer = TeamScorer()

    def test_probe_style_answers(self):
        self.assertIn(self.scorer.version, ("math500-v4-coordinate-spans", "math500-v5-wrapped-labels"))
        self.assertTrue(self.scorer.grade("\\frac{1}{2}", "\n\nFinal answer: 0.5", "").correct)
        self.assertTrue(self.scorer.grade("\\frac{1}{2}", "\n\nFinal answer: \\boxed{\\frac12}", "").correct)
        self.assertFalse(self.scorer.grade("\\frac{1}{2}", "\n\nFinal answer: 2", "").correct)
        empty = self.scorer.grade("3", "\n\nFinal answer:", "")
        self.assertFalse(empty.correct)
        self.assertIsNone(empty.voted)

    def test_reproduces_archived_single_v4(self):
        path = SC_ROOT / SINGLE_V4
        if not path.exists():
            self.skipTest("archived Single v4 CSV not in this checkout")
        csv.field_size_limit(10**9)
        checked = mismatches = 0
        with path.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if not json.loads(row["has_thinking_end"])[0]:
                    continue                      # the team never grades unfinished thinking
                response = json.loads(row["responses"])[0]
                grade = self.scorer.grade(row["gold_answer"], response, row["question"])
                checked += 1
                mismatches += int(grade.correct) != int(row["correct"])
        self.assertGreater(checked, 50)
        self.assertEqual(mismatches, 0)


if __name__ == "__main__":
    unittest.main()
