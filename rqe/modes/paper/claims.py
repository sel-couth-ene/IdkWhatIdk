"""Mode-specific claim schema: what "understanding this paper" means."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from ...core.types import Target

Category = Literal["research_question", "hypothesis", "design", "result", "surprising_result",
                   "interpretation", "limitation"]
REQUIRED_CATEGORIES = {"research_question", "hypothesis", "design", "result", "interpretation", "limitation"}


class Claim(BaseModel):
    id: str = Field(description="K1, K2, ...")
    text: str = Field(description="One self-contained sentence, specific to this paper, with the key numbers if any.")
    category: Category
    importance: int = Field(description="3 = you have not understood the paper without this; 1 = useful detail", ge=1, le=3)
    section_id: str = Field(description="Section id like S4 where the paper supports this claim")

    def to_target(self) -> Target:
        return Target(id=self.id, text=self.text, weight=self.importance, anchor=self.section_id,
                      kind=self.category)


class ClaimSet(BaseModel):
    claims: list[Claim]


def validate_claims(cs: ClaimSet, section_ids: set[str]) -> list[str]:
    """Problems that justify one corrective re-ask. Empty list = OK."""
    probs = []
    if not 10 <= len(cs.claims) <= 15:
        probs.append(f"need 10-15 claims, got {len(cs.claims)}")
    missing = REQUIRED_CATEGORIES - {c.category for c in cs.claims}
    if missing:
        probs.append(f"missing categories: {sorted(missing)}")
    bad = [c.id for c in cs.claims if c.section_id not in section_ids]
    if bad:
        probs.append(f"claims {bad} cite unknown section ids (valid: {sorted(section_ids)})")
    if len({c.id for c in cs.claims}) != len(cs.claims):
        probs.append("duplicate claim ids")
    return probs
