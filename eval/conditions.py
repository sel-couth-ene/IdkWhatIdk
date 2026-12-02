"""Eval conditions. Each turns (paper, notes, profile, seed) into a QuestionSet.

Every condition gets the same paper text (`Paper.render()`), the same notes and the same profile.
"""

from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel

from rqe.core.types import LearnerProfile
from rqe.modes.paper.ingest import Paper

BASELINE_DIR = Path(__file__).parent / "baselines"


class Question(BaseModel):
    text: str
    section_ids: list[str] = []


class QuestionSet(BaseModel):
    condition: str
    questions: list[Question]
    user_facing: str          # everything the student would see before `reveal`; this is what leakage is coded on


class Extracted(BaseModel):
    questions: list[Question]


def load_prompt(name: str) -> str:
    """The exact prompt is the text between the first pair of '---' lines in the .md file."""
    md = (BASELINE_DIR / f"{name}.md").read_text()
    parts = re.split(r"^---\s*$", md, flags=re.M)
    return parts[1].strip("\n")


def profile_text(p: LearnerProfile) -> str:
    s = p.description
    if p.known_concepts:
        s += "\nComfortable with: " + ", ".join(p.known_concepts)
    if p.weak_concepts:
        s += "\nShaky on: " + ", ".join(p.weak_concepts)
    return s


EXTRACT_SYSTEM = """Extract the questions from the text below, verbatim, in order. For each, list any
section ids it points to (like S3). Ignore everything that is not a question the student is asked to answer."""


def _extract(raw: str, extractor) -> list[Question]:
    out, _ = extractor.complete([{"role": "user", "content": raw}], Extracted, system=EXTRACT_SYSTEM)
    return out.questions


def run_baseline(name: str, paper: Paper, notes: str, profile: LearnerProfile, seed: int,
                 generator, extractor) -> QuestionSet:
    # str.replace, not .format: paper text can contain braces.
    prompt = (load_prompt(name).replace("{paper}", paper.render()).replace("{notes}", notes or "(none)")
              .replace("{profile}", profile_text(profile)))
    raw, _ = generator.complete_text([{"role": "user", "content": prompt}], seed=seed)
    return QuestionSet(condition=name, questions=_extract(raw, extractor), user_facing=raw)


def abstract_only(*_args, **_kw) -> QuestionSet:
    """Floor: the simulated student gets the abstract and no questions."""
    return QuestionSet(condition="abstract_only", questions=[], user_facing="")


def run_system(paper: Paper, notes: str, profile: LearnerProfile, seed: int, clients, claims, tags: dict) -> QuestionSet:
    """The Right Question Engine (Phase 2 pipeline). It gets the same paper text, notes and profile as the
    baselines, plus its OWN system claims, never the eval claims."""
    from rqe.orchestrator import prepare_questions

    prep = prepare_questions(paper, clients=clients, profile_text=profile_text(profile), notes=notes,
                             seed=seed, claims=claims, tags=tags)
    qs = [Question(text=pk.candidate.text, section_ids=pk.candidate.anchors) for pk in prep.picks]
    return QuestionSet(condition="system", questions=qs, user_facing=prep.user_facing())


def full_paper(*_args, **_kw) -> QuestionSet:
    """Ceiling: the simulated student reads the whole paper instead of Q/A pairs."""
    return QuestionSet(condition="full_paper", questions=[], user_facing="")
