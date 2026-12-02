"""Shared LangGraph state. Every sub-agent reads/writes only this."""

from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict


class Concept(TypedDict):
    id: str
    name: str
    prereqs: list[str]          # concept ids this one depends on
    rubric: str                 # what a correct understanding must contain (grading anchor, NOT the LLM's own view)


class Probe(TypedDict):
    concept_id: str
    probe_type: str             # key of belief.PROBE_TYPES
    text: str
    eig: float                  # filled by selector


class Diagnosis(TypedDict):
    concept_id: str
    probe_type: str
    obs: str                    # one of belief.OBS
    informative: bool           # False = evasive/generic answer (Brockbank's failed disclosure)
    evidence: str               # quote from the student's answer
    root_cause: str | None      # prereq concept id if the gap is really upstream


class CompassItem(TypedDict):
    concept_id: str
    question: str               # the specific question, in the student's voice
    kind: Literal["misconception", "unaware", "shaky"]
    evidence: str
    status: Literal["proposed", "accepted", "rejected"]


class GraphState(TypedDict, total=False):
    # inputs
    topic: str
    material: str                                   # syllabus / notes / textbook excerpt
    student_text: Annotated[list[str], operator.add]  # anything the student writes freely
    # territory
    concepts: dict[str, Concept]
    # belief state (Brockbank's belief state, pointed inward)
    belief: dict[str, dict[str, float]]             # concept_id -> P(state)
    probe_yield: dict[str, tuple[float, float]]     # probe_type -> Beta(a, b)
    # loop
    candidates: list[Probe]
    current_probe: Probe | None
    answer: dict | None                             # {"text": ..., "confidence": 1-5}
    diagnoses: Annotated[list[Diagnosis], operator.add]
    asked: Annotated[list[str], operator.add]       # "concept_id:probe_type" already used - never repeat
    listened_upto: int                              # index into student_text already processed
    turns: int
    # output
    compass: list[CompassItem]
    next: str                                       # supervisor's routing decision
    done: bool
