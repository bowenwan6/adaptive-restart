"""End-to-end dry run on CPU: collect (fake engine) -> grade (exact scorer) -> evaluate."""

import csv
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from adaptive_restart import collect_pat, evaluate, grade, inspect_run
from adaptive_restart.data import Problem, write_problems
from adaptive_restart.protocol import Protocol

PROBLEMS = [
    Problem("t:0", "What is 6 times 7?", "42", "test", 0),
    Problem("t:1", "Compute one half.", "\\frac{1}{2}", "test", 1),
    Problem("t:2", "How many sides does a hexagon have?", "6", "test", 2),
]


def quiet(fn, argv):
    with redirect_stdout(StringIO()):
        return fn(argv)


class DryRunTests(unittest.TestCase):
    def test_pipeline_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            config = tmp / "protocol.json"
            config.write_text(json.dumps(Protocol(max_think_tokens=2048, budgets=(512, 1024, 2048),
                                                  trajectories_per_problem=2).to_dict()))
            problems = tmp / "problems.jsonl"
            write_problems(problems, PROBLEMS)
            run = tmp / "run"
            argv = ["--split", "test", "--problems-file", str(problems), "--output", str(run),
                    "--config", str(config), "--fake"]
            self.assertEqual(quiet(collect_pat.main, argv), 0)
            stats = json.loads((run / "run_stats.json").read_text())
            self.assertEqual(stats["new_trajectories"], 6)
            manifest = json.loads((run / "manifest.json").read_text())
            self.assertEqual(manifest["engine"]["name"], "fake")
            self.assertEqual(manifest["problems"]["uids"], ["t:0", "t:1", "t:2"])

            quiet(collect_pat.main, argv)                 # resume: nothing left to do
            self.assertEqual(json.loads((run / "run_stats.json").read_text())["new_trajectories"], 0)
            # Memory settings may change on resume (e.g. after an OOM); results do not depend on them.
            quiet(collect_pat.main, argv + ["--gpu-memory-utilization", "0.8", "--wave", "2"])
            changed = tmp / "other.json"
            changed.write_text(json.dumps(Protocol(max_think_tokens=2048, budgets=(512, 1024, 2048),
                                                   trajectories_per_problem=3).to_dict()))
            argv_changed = ["--split", "test", "--problems-file", str(problems), "--output", str(run),
                            "--config", str(changed), "--fake"]
            with self.assertRaisesRegex(SystemExit, "Resume refused"):
                quiet(collect_pat.main, argv_changed)

            self.assertEqual(quiet(grade.main, [str(run), "--scorer", "exact"]), 0)
            graded = run / "trajectories.graded.jsonl"
            self.assertTrue(graded.exists())
            self.assertEqual(json.loads((run / "grade.json").read_text())["scorer"], "exact")

            self.assertEqual(quiet(inspect_run.main, [str(run)]), 0)
            health = json.loads((run / "inspect.json").read_text())
            self.assertTrue(health["graded"])
            self.assertEqual(health["trajectories"], 6)
            self.assertIn(str(2048), health["by_budget"])
            if health["natural_end_rate"]:
                self.assertEqual(health["closing_token_ids"], [151668])

            out = tmp / "eval"
            self.assertEqual(quiet(evaluate.main, ["--dev", str(graded), "--test", str(graded),
                                                   "--out", str(out), "--folds", "3"]), 0)
            with (out / "pareto.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            rules = {r["rule"] for r in rows}
            self.assertEqual(rules, {"single_natural", "fixed", "oracle", "confidence", "forecast"})
            for r in rows:
                self.assertLessEqual(float(r["mean_tokens"]), int(r["budget"]))
            for name in ("forecaster.json", "cv_metrics.json", "restart_summary.json", "summary.json",
                         "restart_values_forced.csv", "restart_values_natural.csv"):
                self.assertTrue((out / name).exists(), name)

            frozen = tmp / "eval_frozen"                  # the trained model, frozen: no --dev, no CV
            self.assertEqual(quiet(evaluate.main, ["--forecaster", str(out / "forecaster.json"),
                                                   "--test", str(graded), "--out", str(frozen),
                                                   "--lambdas", "0", "--answer-mode", "natural"]), 0)
            for name in ("pareto.csv", "pareto_j0.csv", "outcomes.csv", "summary.json", "forecaster.json"):
                self.assertTrue((frozen / name).exists(), name)
            summary = json.loads((frozen / "summary.json").read_text())
            self.assertIsNone(summary["cv_metrics"])
            self.assertEqual(summary["frozen_forecaster"]["path"], str(out / "forecaster.json"))
            with (frozen / "pareto_j0.csv").open() as handle:
                j0 = list(csv.DictReader(handle))
            self.assertTrue(all(int(r["trajectories"]) == int(r["problems"]) for r in j0))
            with (frozen / "outcomes.csv").open() as handle:
                outcomes = list(csv.DictReader(handle))
            self.assertEqual({r["rule"] for r in outcomes}, {"single_natural", "fixed", "oracle", "forecast"})
            for r in outcomes:
                self.assertLessEqual(int(r["tokens"]), int(r["budget"]))


if __name__ == "__main__":
    unittest.main()
