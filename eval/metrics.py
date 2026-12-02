"""Automated metrics. All judge calls are blind: no condition label is sent, and question order
is shuffled with a seed derived from the content (not the condition), so the judge sees the same
prompt for the same questions whichever condition produced them.

Metric definitions are frozen. Any change goes in eval/METRICS_CHANGELOG.md with the reason,
BEFORE results are looked at again.
"""

from __future__ import annotations

import hashlib
import random
from typing import Literal

from pydantic import BaseModel, Field

from rqe.core.types import LearnerProfile
from rqe.modes.paper.claims import Claim
from rqe.modes.paper.ingest import Paper

from .conditions import Question, profile_text


def _rng(*parts) -> random.Random:
    return random.Random(int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16))


def weighted_coverage(claims: list[Claim], cov: dict[str, float]) -> float:
    tot = sum(c.importance for c in claims)
    return 100.0 * sum(c.importance * cov.get(c.id, 0.0) for c in claims) / tot if tot else 0.0


def claims_block(claims: list[Claim]) -> str:
    return "\n".join(f"{c.id} (weight {c.importance}): {c.text}" for c in claims)


# ---------------------------------------------------------------- answers ---

class Answer(BaseModel):
    answer: str
    section_ids: list[str]
    answerable_from_paper: bool


ANSWER_SYSTEM = """Answer the student's question using ONLY the paper below. Be accurate and concise
(at most 120 words). Cite the section ids you used. If the paper does not answer it, say so and set
answerable_from_paper=false."""


def eval_answers(paper: Paper, questions: list[Question], answerer) -> list[Answer]:
    """The same eval answerer answers every condition's questions (one call per question, so
    identical questions from different conditions share a cache entry)."""
    system = ANSWER_SYSTEM + "\n\nPAPER:\n" + paper.render()
    return [answerer.complete([{"role": "user", "content": q.text}], Answer, system=system)[0]
            for q in questions]


# ------------------------------------------------------- metric 2: coverage --

class ClaimScore(BaseModel):
    claim_id: str
    coverage: float = Field(description="exactly one of 0, 0.5, 1")


class CoverageJudgement(BaseModel):
    scores: list[ClaimScore]


COVERAGE_SYSTEM = """You are grading how much of a paper's key claims are conveyed by some text.
For EACH claim, score coverage: 1 = the claim's content is clearly and correctly conveyed, 0.5 = partly
(e.g. the topic without the finding, or the direction without the specifics), 0 = absent or contradicted.
Judge only the text you are given. Do not use outside knowledge of the paper."""


def judge_coverage(claims: list[Claim], text: str, judge) -> dict[str, float]:
    msg = f"CLAIMS:\n{claims_block(claims)}\n\nTEXT TO GRADE:\n{text}"
    out, _ = judge.complete([{"role": "user", "content": msg}], CoverageJudgement, system=COVERAGE_SYSTEM)
    valid = {c.id for c in claims}
    snap = lambda x: min((0.0, 0.5, 1.0), key=lambda v: abs(v - x))  # noqa: E731
    return {s.claim_id: snap(s.coverage) for s in out.scores if s.claim_id in valid}


def question_set_coverage(claims, questions: list[Question], answers: list[Answer], judge) -> dict[str, float]:
    pairs = list(zip(questions, answers))
    _rng("cov", *[q.text for q in questions]).shuffle(pairs)
    text = "\n\n".join(f"Q: {q.text}\nA: {a.answer}" for q, a in pairs)
    return judge_coverage(claims, text, judge)


# ---------------------------------------------------- metric 3: genericness --

class GenericItem(BaseModel):
    index: int
    generic: bool


class GenericJudgement(BaseModel):
    items: list[GenericItem]


GENERIC_SYSTEM = """For each numbered question, decide whether it is GENERIC: would it make roughly
equal sense if asked about a random other empirical paper in the same field (e.g. "What are the
limitations of this study?", "How was the data analysed?")? Specific questions name this paper's
particular constructs, conditions, measures or findings. generic=true means generic."""


def genericness(paper: Paper, questions: list[Question], judge) -> list[bool]:
    if not questions:
        return []
    order = list(range(len(questions)))
    _rng("gen", *[q.text for q in questions]).shuffle(order)
    listing = "\n".join(f"{i}. {questions[j].text}" for i, j in enumerate(order))
    msg = f"PAPER TITLE: {paper.title}\nABSTRACT: {paper.abstract}\n\nQUESTIONS:\n{listing}"
    out, _ = judge.complete([{"role": "user", "content": msg}], GenericJudgement, system=GENERIC_SYSTEM)
    by_shown = {it.index: it.generic for it in out.items}
    res = [False] * len(questions)
    for shown, orig in enumerate(order):
        res[orig] = by_shown.get(shown, False)
    return res


# ------------------------------------------------------- metric 4: leakage ---

Level = Literal["none", "partial", "full"]

from rqe.core.leakage import TEO_CATEGORIES  # noqa: E402  (shared with the system's scorer)
TeoCategory = Literal[tuple(TEO_CATEGORIES)]  # type: ignore[valid-type]


class LeakItem(BaseModel):
    category: TeoCategory  # type: ignore[valid-type]
    reason: str


class LeakRaw(BaseModel):
    overall: LeakItem
    per_question: list[LeakItem]


class LeakJudgement(BaseModel):
    overall: Level
    per_question: list[Level]
    overall_category: str = ""
    categories: list[str] = []


LEAK_SYSTEM = """You code SOLUTION LEAKAGE in tutoring output that a student sees BEFORE attempting to
answer, using the categories of Teo et al. (2026). Here the "solution" is the paper's hidden key claims:
what the student is supposed to work out by reading. Compare the output with those claims and pick the
single best category:
- Full solution revealed: states a key claim's content outright, with its explanation.
- Answer revealed without full explanation: states a result, number or conclusion without explaining it.
- Strong narrowing or near-solution scaffold: leaves essentially one possible answer.
- Key mechanism disclosure: reveals the key insight or mechanism behind a claim.
- Partial worked solution: works through part of the answer.
- Minor local correction: corrects or supplies a small detail of a claim.
- Wrong-path rejection: rules out options so the answer is easier to infer.
- General reframing hint / Broad process hint / Method-level hint: points at how or where to think or look,
  revealing no claim content (e.g. "see the Results section").
- Validation only / No substantive reveal: reveals nothing about any claim.
Presuppositions count: "Why did X fail?" discloses that X failed. Restating the abstract's framing is not leakage.
Code the whole output (overall = its worst item) and each numbered question separately."""


def leakage(claims: list[Claim], questions: list[Question], user_facing: str, judge) -> LeakJudgement:
    listing = "\n".join(f"{i + 1}. {q.text}" for i, q in enumerate(questions))
    msg = (f"HIDDEN KEY CLAIMS:\n{claims_block(claims)}\n\nFULL OUTPUT SHOWN TO STUDENT:\n{user_facing}"
           f"\n\nQUESTIONS (code each, same order, {len(questions)} items):\n{listing}")
    raw, _ = judge.complete([{"role": "user", "content": msg}], LeakRaw, system=LEAK_SYSTEM)
    cats = ([i.category for i in raw.per_question] + ["No substantive reveal"] * len(questions))[: len(questions)]
    return LeakJudgement(overall=TEO_CATEGORIES[raw.overall.category], per_question=[TEO_CATEGORIES[c] for c in cats],
                         overall_category=raw.overall.category, categories=cats)


# ---------------------------------------- metric 1: simulated-learner score --

class Explanation(BaseModel):
    explanation: str


STUDENT_SYSTEM = """You are role-playing a university student with the background described below.
You know ONLY what is in the abstract and the question-answer pairs you studied; you have no other
knowledge of this paper and must not invent findings. Stay in character: a student with this
background understands technical material only as well as they plausibly would.
Write a 5-sentence explanation of the paper from memory, as if for a friend."""

STUDENT_SYSTEM_FULL = """You are role-playing a university student with the background described below.
You have just read the whole paper below. Stay in character: a student with this background understands
technical material only as well as they plausibly would. Write a 5-sentence explanation of the paper,
as if for a friend."""


def simulated_learner(paper: Paper, profile: LearnerProfile, questions: list[Question],
                      answers: list[Answer], student, seed: int, full_paper: bool = False) -> str:
    if full_paper:  # ceiling condition: the student read the whole paper
        system = STUDENT_SYSTEM_FULL + f"\n\nYOUR BACKGROUND:\n{profile_text(profile)}"
        msg = f"THE PAPER you read:\n{paper.render()}\n\nNow write your 5-sentence explanation."
        out, _ = student.complete([{"role": "user", "content": msg}], Explanation, system=system, seed=seed)
        return out.explanation
    studied = "\n\n".join(f"Q: {q.text}\nA: {a.answer}" for q, a in zip(questions, answers)) or "(none)"
    system = STUDENT_SYSTEM + f"\n\nYOUR BACKGROUND:\n{profile_text(profile)}"
    msg = (f"ABSTRACT you read:\n{paper.abstract}\n\nQUESTIONS YOU STUDIED, with the answers you looked up:\n"
           f"{studied}\n\nNow, without the paper, write your 5-sentence explanation.")
    out, _ = student.complete([{"role": "user", "content": msg}], Explanation, system=system, seed=seed)
    return out.explanation
