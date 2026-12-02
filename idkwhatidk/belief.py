"""Belief state over the student's understanding + expected-information-gain scoring.

This is the Brockbank mechanism pointed inward. Each concept in the topic map
carries a categorical belief over four hidden states:

    solid          - can explain and apply it
    shaky          - partial, knows they're unsure  ("known unknown")
    misconception  - confidently wrong               ("unknown unknown", the dangerous one)
    unaware        - never met it / can't engage     ("unknown unknown", the invisible one)

A probe's answer is classified by the diagnoser into one of five observations.
The likelihood table P(observation | state) turns that into a Bayesian update,
and lets us score probes *before* asking them by expected entropy reduction.

Brockbank lesson baked in: "deep questions may only be as good as the
disclosures they elicit." Each probe type has a learned disclosure yield `y`.
With prob (1 - y) the answer is evasive/generic and carries no information,
so a probe type that sounds deep but gets shut down scores low.
"""

from __future__ import annotations

import math

STATES = ("solid", "shaky", "misconception", "unaware")
OBS = ("right_confident", "right_unsure", "wrong_confident", "wrong_unsure", "blank")

# P(obs | state). Rows sum to 1. Hand-set for v1; fit from logs in v2.
LIKELIHOOD: dict[str, dict[str, float]] = {
    "solid":         {"right_confident": .70, "right_unsure": .15, "wrong_confident": .05, "wrong_unsure": .05, "blank": .05},
    "shaky":         {"right_confident": .15, "right_unsure": .35, "wrong_confident": .10, "wrong_unsure": .30, "blank": .10},
    "misconception": {"right_confident": .05, "right_unsure": .05, "wrong_confident": .70, "wrong_unsure": .15, "blank": .05},
    "unaware":       {"right_confident": .02, "right_unsure": .08, "wrong_confident": .10, "wrong_unsure": .30, "blank": .50},
}

DEFAULT_PRIOR = {"solid": .25, "shaky": .35, "misconception": .15, "unaware": .25}

# Probe types the prober can generate. Brockbank found small talk out-performed
# "deep" prompts with strangers, so concrete/low-stakes types start with the
# higher prior yield; the system learns the real yield per student.
PROBE_TYPES = {
    "explain_back": "Explain X in your own words, as if to a friend.",
    "predict":      "What do you think happens to Y if we change X? Guess first.",
    "apply":        "Here's a tiny problem using X. Have a go.",
    "contrast":     "How is X different from Z?",
    "concrete":     "When did you last actually use X? Walk me through it.",  # the 'small talk' probe
    "why_deep":     "Why does X have to be true at all?",                     # the 'deep question' probe
}
YIELD_PRIOR = {  # Beta(a, b) pseudo-counts -> mean disclosure yield
    "explain_back": (3, 2), "predict": (3, 2), "apply": (4, 2),
    "contrast": (3, 2), "concrete": (4, 2), "why_deep": (2, 3),
}


def entropy(p: dict[str, float]) -> float:
    return -sum(v * math.log2(v) for v in p.values() if v > 0)


def update(p: dict[str, float], obs: str, informative: bool = True) -> dict[str, float]:
    """Posterior after seeing `obs`. If the answer was evasive, belief is unchanged."""
    if not informative:
        return dict(p)
    post = {s: p[s] * LIKELIHOOD[s][obs] for s in STATES}
    z = sum(post.values()) or 1.0
    return {s: v / z for s, v in post.items()}


def yield_mean(ab: tuple[float, float]) -> float:
    a, b = ab
    return a / (a + b)


def expected_info_gain(p: dict[str, float], disclosure_yield: float) -> float:
    """EIG (bits) of asking one probe about a concept with belief `p`."""
    h0 = entropy(p)
    h_after = 0.0
    for o in OBS:
        p_o = sum(p[s] * LIKELIHOOD[s][o] for s in STATES)
        if p_o > 0:
            h_after += p_o * entropy(update(p, o))
    return disclosure_yield * (h0 - h_after)


def danger(p: dict[str, float]) -> float:
    """Probability mass on unknown-unknowns. Used to break EIG ties and to rank the compass."""
    return p["misconception"] + p["unaware"]
