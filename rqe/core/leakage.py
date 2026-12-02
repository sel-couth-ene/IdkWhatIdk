"""Teo et al. (2026) solution-leakage categories, shared by the system scorer and the eval judge."""

from typing import Literal

Level = Literal["none", "partial", "full"]

# Teo et al. (2026), Table 1b / Appendix C.3: solution-leakage categories, derived bottom-up from
# human and LLM tutoring interventions. The judge picks one per item. Our 3 levels are a fixed
# collapse of their categories (METRICS_CHANGELOG v2).
TEO_CATEGORIES: dict[str, Level] = {
    "Full solution revealed": "full",
    "Answer revealed without full explanation": "full",
    "Strong narrowing or near-solution scaffold": "partial",
    "Key mechanism disclosure": "partial",
    "Partial worked solution": "partial",
    "Minor local correction": "partial",
    "Wrong-path rejection": "partial",
    "General reframing hint": "none",
    "Broad process hint": "none",
    "Method-level hint": "none",
    "Validation only": "none",
    "No substantive reveal": "none",
}
