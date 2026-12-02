"""Paper-mode agents for Phase 2: QuestionGenerator, Answerer (hidden), the scorer's judging prompt, and the leak gate.

Single-prompt check:
- QuestionGenerator on its own is roughly B1 without the final selection step: one well-written prompt
  can produce good candidates. Its value here is volume and variety (N candidates of mixed types),
  so the scorer has something to measure.
- Answerer: answering a question from the paper is a single-prompt task. Its value is that the answers
  are hidden and used to *measure* each question (D1).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from ...core.leakage import TEO_CATEGORIES
from .claims import Claim
from .ingest import Paper

QType = Literal["clarification", "mechanism", "design_choice", "falsification", "connection", "result"]


class GenQuestion(BaseModel):
    text: str
    qtype: QType
    section_ids: list[str] = Field(description="section ids like S4 that answer it")
    target_claim_ids: list[str] = Field(description="ids of the key claims this question is meant to surface")


class GenQuestions(BaseModel):
    questions: list[GenQuestion]


GEN_SYSTEM = """You write candidate study questions for a student reading a research paper. Another
process will test every candidate and keep the best few, so give VARIETY and VOLUME, not a polished top 5.

You get the paper and a hidden list of its key claims, with how likely the student already knows each one.
Aim questions at the claims the student is least likely to know, weighted by importance. Write exactly {n}
candidates, mixing these types:
- result: what was found for a specific comparison/measure (asked neutrally)
- clarification: what a specific construct, measure or condition in this paper is
- mechanism: how or why a specific effect or method works, as the paper explains it
- design_choice: why this paper chose this design over a plausible alternative
- falsification: what result would have contradicted this paper's hypothesis or interpretation
- connection: how a specific finding relates to a concept the student already knows (see profile)

Hard rules:
- Each question must be answerable from the paper and cite the section ids that answer it.
- Each question must be specific to THIS paper (name its conditions, measures, constructs).
- NEVER put a claim's content in the question. No results, numbers, directions or conclusions, and no
  presuppositions ("Why did X fail?" reveals that X failed). Ask neutrally ("How did X compare with Y?").
  The hidden claims are for aiming only. A question that leaks will be thrown away.
- Broad but paper-specific questions are good when their answer covers several claims."""


def generate_candidates(paper: Paper, claims: list[Claim], p_known: dict[str, float], profile_text: str,
                        notes: str, n: int, client, seed: int = 0) -> list[GenQuestion]:
    claim_lines = "\n".join(f"{c.id} [{c.category}, importance {c.importance}, P(student knows)={p_known.get(c.id, 0):.2f}]"
                            f" (see {c.section_id}): {c.text}" for c in claims)
    system = GEN_SYSTEM.replace("{n}", str(n)) + "\n\nPAPER:\n" + paper.render()
    msg = (f"STUDENT PROFILE:\n{profile_text}\n\nSTUDENT NOTES:\n{notes or '(none)'}\n\n"
           f"HIDDEN KEY CLAIMS (never reveal):\n{claim_lines}\n\nWrite {n} candidates.")
    out, _ = client.complete([{"role": "user", "content": msg}], GenQuestions, system=system, seed=seed)
    return out.questions[: max(n, 1)]


# ------------------------------------------------------------------ answerer --

class HiddenAnswer(BaseModel):
    index: int
    answer: str
    section_ids: list[str]
    answerable_from_paper: bool


class HiddenAnswers(BaseModel):
    answers: list[HiddenAnswer]


ANSWER_SYSTEM = """Answer each numbered question using ONLY the paper below, accurately and concisely
(at most 100 words each), citing the section ids you used. If the paper does not answer a question,
say so and set answerable_from_paper=false. Answer every question, in order, with its index."""


def answer_candidates(paper: Paper, questions: list[str], client) -> list[HiddenAnswer]:
    """One call answers all candidates. It's cheaper and faster than N calls, and the paper is cached either way."""
    system = ANSWER_SYSTEM + "\n\nPAPER:\n" + paper.render()
    listing = "\n".join(f"{i}. {q}" for i, q in enumerate(questions))
    out, _ = client.complete([{"role": "user", "content": listing}], HiddenAnswers, system=system)
    by = {a.index: a for a in out.answers}
    return [by.get(i, HiddenAnswer(index=i, answer="", section_ids=[], answerable_from_paper=False))
            for i in range(len(questions))]


# -------------------------------------------------------------- scorer judge --

class ClaimCov(BaseModel):
    claim_id: str
    coverage: float = Field(description="0 to 1: how fully the ANSWER conveys this claim")


class CandidateJudgement(BaseModel):
    coverage: list[ClaimCov]
    generic: float = Field(description="0 = specific to this paper, 1 = would fit a random other paper")
    leak_category: Literal[tuple(TEO_CATEGORIES)] = Field(  # type: ignore[valid-type]
        description="Teo et al. leakage category of the QUESTION TEXT alone")


SCORER_SYSTEM = """You evaluate one candidate study question for a paper, using its hidden answer.
1. coverage: for EACH key claim, how fully does the ANSWER convey it? 1 = fully and correctly, 0.5 = partly,
   0 = not at all. Values in between are allowed.
2. generic: would the QUESTION make roughly equal sense for a random other empirical paper in the field?
   (0 = clearly specific, 1 = fully generic)
3. leak_category: how much of the key claims the QUESTION TEXT ALONE (not the answer) reveals to a student
   before they attempt it. Pick one category: {cats}. A presupposition ("Why did X fail?") reveals that X failed.
   Naming conditions, measures or sections is fine."""


def judge_candidate(title_abstract: str, claims: list[Claim], question: str, answer: str, client,
                    categories: list[str]) -> CandidateJudgement:
    system = SCORER_SYSTEM.replace("{cats}", "; ".join(categories))
    claim_lines = "\n".join(f"{c.id}: {c.text}" for c in claims)
    msg = f"{title_abstract}\n\nKEY CLAIMS:\n{claim_lines}\n\nQUESTION: {question}\n\nHIDDEN ANSWER: {answer}"
    out, _ = client.complete([{"role": "user", "content": msg}], CandidateJudgement, system=system)
    return out


# ----------------------------------------------------------------- leak gate --

class GateItem(BaseModel):
    index: int
    leak_category: Literal[tuple(TEO_CATEGORIES)]  # type: ignore[valid-type]
    reason: str


class GateResult(BaseModel):
    items: list[GateItem]


GATE_SYSTEM = """You are the last check before questions are shown to a student who has NOT read the paper's
results yet. For each numbered question, decide how much of the hidden key claims the QUESTION TEXT ALONE
gives away. Be strict. Presuppositions are leaks: "Why did X not improve Y?" reveals that X did not improve Y;
"Which trait stood out as hardest?" reveals that one trait was hardest. Neutral questions ("How did Y compare
across conditions?") are fine, and so is naming the paper's conditions, measures and sections.
Pick one category per question: {cats}."""


def leak_gate(claims: list[Claim], questions: list[str], client) -> list[GateItem]:
    system = GATE_SYSTEM.replace("{cats}", "; ".join(TEO_CATEGORIES))
    claim_lines = "\n".join(f"{c.id}: {c.text}" for c in claims)
    listing = "\n".join(f"{i}. {q}" for i, q in enumerate(questions))
    out, _ = client.complete([{"role": "user", "content": f"HIDDEN KEY CLAIMS:\n{claim_lines}\n\nQUESTIONS:\n{listing}"}],
                             GateResult, system=system)
    by = {it.index: it for it in out.items}
    return [by.get(i, GateItem(index=i, leak_category="Strong narrowing or near-solution scaffold", reason="not coded"))
            for i in range(len(questions))]
