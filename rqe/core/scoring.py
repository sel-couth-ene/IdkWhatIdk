"""InfoGainScorer: shared core, mode-agnostic (works on Targets, not paper claims).

For candidate q with hidden answer a_q:
    coverage[q][k] in [0, 1] = how fully a_q conveys target k            (judged by the scorer agent)
    gain(q | S)  = Σ_k w_k · (1 − p_k) · max(0, coverage[q][k] − max_{s∈S} coverage[s][k])
                   (marginal coverage of targets the learner doesn't know yet; redundancy is built in)
    score(q | S) = gain(q | S) · (1 − λ_generic · generic_q)
Leakage is a constraint, not a weight: a candidate whose question text leaks (Teo level partial or full)
is dropped. Leaking candidates are used, with a heavy penalty, only if too few clean ones remain to reach min_k.

Greedy set selection: repeatedly add the candidate with the highest score(q | S), stop at max_k or when
the best marginal score falls below min_gain (after at least min_k). Diversity comes from the marginal term.

Single-prompt check: this is the part one prompt can't do. B1 *asks* the model to imagine which questions'
answers cover the most claims. Here the answers are actually generated, coverage is actually judged
per claim, and the set is chosen by arithmetic.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .types import Target


@dataclass
class Candidate:
    id: str
    text: str
    anchors: list[str]
    qtype: str = ""
    coverage: dict[str, float] = field(default_factory=dict)  # target id -> [0, 1]
    generic: float = 0.0                                       # 0 = specific, 1 = generic
    leak: str = "none"                                         # none | partial | full (Teo-collapsed)
    meta: dict = field(default_factory=dict)


@dataclass
class ScoringConfig:
    lambda_generic: float = 0.5
    leak_fallback_penalty: float = 0.2   # multiplier for leaking candidates when used as a fallback
    min_k: int = 3
    max_k: int = 5
    min_gain: float = 0.05               # in weight units (one fully covered weight-1 target = 1.0)


@dataclass
class Pick:
    candidate: Candidate
    marginal_gain: float
    score: float
    new_targets: dict[str, float]        # target id -> coverage gained by this pick


def marginal_gain(c: Candidate, targets: list[Target], p: dict[str, float], best: dict[str, float]) -> tuple[float, dict]:
    g, new = 0.0, {}
    for t in targets:
        d = max(0.0, c.coverage.get(t.id, 0.0) - best.get(t.id, 0.0))
        if d > 0:
            g += t.weight * (1.0 - p.get(t.id, 0.0)) * d
            new[t.id] = d
    return g, new


def expected_gain(c: Candidate, targets: list[Target], p: dict[str, float]) -> float:
    """Standalone expected gain Σ w_k (1 − p_k) coverage_k (no redundancy term)."""
    return marginal_gain(c, targets, p, {})[0]


def greedy_select(cands: list[Candidate], targets: list[Target], p: dict[str, float],
                  cfg: ScoringConfig | None = None) -> list[Pick]:
    cfg = cfg or ScoringConfig()
    clean = [c for c in cands if c.leak == "none"]
    pool = clean if len(clean) >= cfg.min_k else cands
    best: dict[str, float] = {}
    picks: list[Pick] = []
    remaining = list(pool)
    while remaining and len(picks) < cfg.max_k:
        scored = []
        for c in remaining:
            g, new = marginal_gain(c, targets, p, best)
            s = g * (1.0 - cfg.lambda_generic * c.generic)
            if c.leak != "none":
                s *= cfg.leak_fallback_penalty
            scored.append((s, g, new, c))
        # deterministic tie-break: score, then candidate id
        scored.sort(key=lambda x: (-x[0], x[3].id))
        s, g, new, c = scored[0]
        if len(picks) >= cfg.min_k and s < cfg.min_gain:
            break
        picks.append(Pick(c, round(g, 4), round(s, 4), new))
        for k, d in new.items():
            best[k] = best.get(k, 0.0) + d
        remaining.remove(c)
    return picks
