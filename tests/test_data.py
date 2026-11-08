import unittest

from adaptive_restart.data import clean_dev_gold, dev_problems, last_boxed, math500_problems


class DataTests(unittest.TestCase):
    def test_last_boxed(self):
        self.assertEqual(last_boxed(r"so \boxed{1} then \boxed{\frac{1}{2}}."), r"\frac{1}{2}")
        self.assertEqual(last_boxed(r"\boxed{\{1,2\}}"), r"\{1,2\}")
        self.assertEqual(last_boxed(r"\fbox{7}"), "7")
        self.assertIsNone(last_boxed("no answer here"))
        self.assertIsNone(last_boxed(r"\boxed{unclosed"))

    def test_clean_dev_gold(self):
        self.assertEqual(clean_dev_gold(r"k = \frac{-33}{2}"), r"\frac{-33}{2}")
        self.assertEqual(clean_dev_gold("x=5"), "5")
        self.assertEqual(clean_dev_gold("(1, 2)"), "(1, 2)")
        self.assertEqual(clean_dev_gold(r"y = 2x + 3"), "y = 2x + 3")     # an equation, keep it
        self.assertEqual(clean_dev_gold(r"x = \pi"), r"\pi")

    def test_math500_slice(self):
        rows = [{"problem": f"q{i}", "answer": f" {i} ", "unique_id": f"test/x/{i}.json",
                 "level": 3, "subject": "Algebra"} for i in range(20)]
        problems = math500_problems(rows, 10, 5)
        self.assertEqual([p.uid for p in problems], [f"math500:{i}" for i in range(10, 15)])
        self.assertEqual(problems[0].gold, "10")
        self.assertEqual(problems[0].level, "3")
        with self.assertRaises(ValueError):
            math500_problems(rows, 18, 5)

    def test_dev_sample_excludes_math500_and_unboxed(self):
        rows = {"algebra": [
            {"problem": "Same  as   MATH-500", "level": "Level 3", "solution": r"\boxed{1}"},
            {"problem": "Fresh one", "level": "Level 4", "solution": r"\boxed{2}"},
            {"problem": "No box", "level": "Level 4", "solution": "2"},
            {"problem": "Easy", "level": "Level 1", "solution": r"\boxed{3}"},
        ]}
        dev = dev_problems(rows, n=2, seed=0, exclude_questions=["Same as MATH-500"])
        self.assertEqual({p.question for p in dev}, {"Fresh one", "Easy"})
        hard = dev_problems(rows, n=1, seed=0, levels=("Level 4", "Level 5"))
        self.assertEqual(hard[0].uid, "math_train:algebra:1")
        self.assertEqual(dev_problems(rows, n=2, seed=0), dev_problems(rows, n=2, seed=0))
        with self.assertRaises(ValueError):
            dev_problems(rows, n=4, seed=0)


if __name__ == "__main__":
    unittest.main()
