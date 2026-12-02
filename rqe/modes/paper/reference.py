"""ReferenceModel (hidden): the 10-15 key claims that make up "understanding the paper".

Two instances exist, and they must stay separate:
  * system claims  (role `reference_model`): what the InfoGainScorer optimises against.
  * eval claims    (role `eval_reference`, a different model and prompt): what the judge
                   scores against. The system never sees them. Otherwise the system would be
                   graded on the same rubric it optimised for, and the comparison with B1 would be rigged.

Single-prompt check: claim extraction on its own is something one good prompt can do. The
value is in keeping the claims hidden and using them to *score* questions (D1), not in extracting them.
"""

from __future__ import annotations

import json
from pathlib import Path

from .claims import ClaimSet, validate_claims
from .ingest import Paper

SYSTEM_PROMPT = """You are building a hidden answer key for a paper. A student will never see it.
Extract the 10-15 KEY CLAIMS that together make up "understanding this paper": someone who can
state all of them has understood it, and someone missing an importance-3 claim has not.

Cover every one of these categories:
- research_question: the question the paper asks
- hypothesis: each tested prediction
- design: the design and key manipulations (conditions, N, measures), only what is needed to understand the results
- result: main results, with the actual numbers when the paper gives them
- surprising_result: results that contradict the hypotheses or intuition (only if the paper has them)
- interpretation: how the authors explain the results
- limitation: limitations the authors state or that clearly follow from the design

Rules: each claim is one specific sentence that could NOT be written about another paper.
Cite the section id (e.g. S4) where the paper supports it. Use ids K1, K2, ...
importance: 3 = essential, 2 = important, 1 = useful detail."""

EVAL_PROMPT = """You are writing a grading rubric for a reading comprehension test on the paper below.
List the 10-15 propositions a grader should look for in a student's summary of this paper.
Each must be a precise, checkable sentence tied to THIS paper (not generic), drawn from these
kinds: research_question, hypothesis, design, result, surprising_result (if any), interpretation,
limitation. Include at least one of each kind except surprising_result. Prefer concrete findings
(direction, size, which condition) over vague ones. Weight each 1-3 (3 = a summary missing it fails).
Give the supporting section id. Ids K1, K2, ..."""


def extract_claims(paper: Paper, client, *, eval_side: bool = False, out_dir: str | Path | None = None) -> ClaimSet:
    system = (EVAL_PROMPT if eval_side else SYSTEM_PROMPT) + "\n\nPAPER:\n" + paper.render()
    messages = [{"role": "user", "content": "Extract the claims as JSON."}]
    cs, _ = client.complete(messages, ClaimSet, system=system)
    probs = validate_claims(cs, {s.id for s in paper.sections})
    if probs:  # one corrective re-ask, then accept what we have and record the problems
        messages += [{"role": "assistant", "content": cs.model_dump_json()},
                     {"role": "user", "content": "Fix these problems and return the full list again: " + "; ".join(probs)}]
        cs, _ = client.complete(messages, ClaimSet, system=system)
        probs = validate_claims(cs, {s.id for s in paper.sections})
    if out_dir:
        p = Path(out_dir)
        p.mkdir(parents=True, exist_ok=True)
        name = "eval_claims" if eval_side else "system_claims"
        (p / f"{paper.paper_id}.{name}.json").write_text(
            json.dumps({"claims": cs.model_dump()["claims"], "validation_problems": probs}, indent=2))
    return cs
