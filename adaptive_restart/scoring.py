"""Grade answers with the team's MATH-500 scorer (self_consistency, math500-v4 or v5).

``TeamScorer.grade`` makes the same calls as budget-forcing's ``score_final``:
extract the final answer from the text after ``</think>``, run a one-sample
vote (an unparseable answer abstains) and check mathematical equivalence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .team import SC, import_team_scorer, provenance, require_repo


@dataclass(frozen=True)
class Grade:
    extracted: str | None
    voted: str | None
    correct: bool


class TeamScorer:
    name = "team"

    def __init__(self, sc_repo=None):
        root = require_repo(SC, sc_repo)
        self.module = import_team_scorer(root)
        self.version = self.module.EVALUATION_VERSION
        self.provenance = {**(provenance(SC, root) or {}), "evaluation_version": self.version}

    def grade(self, gold: str, response_text: str | None, question: str) -> Grade:
        text = (response_text or "").replace("<|im_end|>", "")
        candidate = self.module.extract_math_answer(text) if text.strip() else None
        voted = self.module.math_majority_vote([candidate], question=question)
        correct = bool(self.module.math_answers_equivalent(gold.strip(), voted, question=question))
        return Grade(candidate, voted, correct)


class ExactScorer:
    """Tests and --fake dry runs only: last 'Final answer:' line, exact match. Never for results."""

    name = "exact"
    version = "exact-test-only"
    provenance = {"warning": "test-only scorer, not the team scorer"}

    def grade(self, gold: str, response_text: str | None, question: str) -> Grade:
        matches = re.findall(r"final answer\s*[:=]\s*([^\n]*)", response_text or "", re.I)
        candidate = matches[-1].strip() if matches and matches[-1].strip() else None

        def norm(text):
            return re.sub(r"\s+", "", text).strip("$.")

        correct = candidate is not None and norm(candidate) == norm(gold)
        return Grade(candidate, candidate, correct)
