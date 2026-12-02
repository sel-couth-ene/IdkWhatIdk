"""Mode-agnostic types used by the shared core (learner model, scorer, orchestrator).

A mode (read a paper, office-hours prep, ...) turns its source into `Target`s:
the weighted things that make up "understanding" in that mode. In paper mode a
Target is a key claim. The core only ever sees Targets, never Claims.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class Target(BaseModel):
    id: str
    text: str
    weight: int = Field(ge=1, le=3)
    anchor: str                     # where in the source it lives (paper mode: section id)
    kind: str = ""                  # mode-specific category


class LearnerProfile(BaseModel):
    name: str
    description: str                # free-text self-description, e.g. "2nd-year psych, weak on Bayesian stats"
    known_concepts: list[str] = []
    weak_concepts: list[str] = []
