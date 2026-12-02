"""Sub-agents. Each is one LangGraph node = one focused LLM call with one job.

Every agent takes an `llm(system_prompt, user_payload) -> dict` callable that
returns parsed JSON. Plug in any model (Claude, a local model, ...). When `llm`
is None the agents fall back to deterministic stubs so the graph can be run
and tested end-to-end without an API key.
"""

from __future__ import annotations

import json
import re
from typing import Callable

from . import belief as B
from .state import CompassItem, Diagnosis, GraphState, Probe

LLM = Callable[[str, str], dict] | None

# ---------------------------------------------------------------- prompts ---

MAPPER_PROMPT = """You build the TERRITORY: the concept map a student must know for this topic.
You can't find what a student doesn't know they don't know without a map of what there is to know.
From the material, output 5-15 concepts as JSON {"concepts":[{id,name,prereqs:[ids],rubric}]}.
`rubric` = the 1-3 claims a correct understanding MUST contain. Include prerequisites the material
assumes but never states - those are where unknown-unknowns hide."""

LISTENER_PROMPT = """You read what the student wrote freely (notes, explanations, questions).
Flag confusion SIGNALS, not topics: hedges ("I guess", "sort of"), hand-waving, circular definitions,
contradictions between sentences, confident claims that violate a rubric, concepts conspicuously absent.
Do NOT judge fluency as understanding - verbose is not the same as correct.
Output {"signals":[{concept_id, obs, informative, evidence}]} using obs in %s.""" % (list(B.OBS),)

PROBER_PROMPT = """You write diagnostic probes - short, low-stakes questions whose ANSWER will reveal
which state the student is in for a concept (solid / shaky / misconception / unaware).
A probe is only as good as the disclosure it elicits: prefer concrete, answerable, guess-friendly
prompts over impressive 'deep' ones. Never sound like a test. For each target concept write one probe
per requested type. Output {"probes":[{concept_id, probe_type, text}]}."""

DIAGNOSER_PROMPT = """You grade ONE student answer against the concept RUBRIC (not against how you
would have answered). Combine correctness with the student's self-rated confidence (1-5):
  right+conf>=4 -> right_confident, right+conf<4 -> right_unsure,
  wrong+conf>=4 -> wrong_confident, wrong+conf<4 -> wrong_unsure, no real attempt -> blank.
Set informative=false if the answer is generic/evasive and reveals nothing either way.
If the error is really caused by a prerequisite, set root_cause to that concept id.
Output {obs, informative, evidence, root_cause}."""

COMPASS_PROMPT = """You are the Confusion Compass writer. Turn each diagnosed gap into ONE specific
question the student could ask, written in the STUDENT'S voice, e.g.
vague: "I don't get backprop" -> specific: "Why do I need the chain rule to get the gradient of an early layer?"
For misconceptions, name the wrong belief gently ("I think X - is that actually true?").
Output {"items":[{concept_id, question, kind, evidence}]}."""


def _call(llm: LLM, prompt: str, payload: dict) -> dict | None:
    return None if llm is None else llm(prompt, json.dumps(payload, default=str))


# ----------------------------------------------------------------- agents ---

def make_mapper(llm: LLM):
    def mapper(state: GraphState) -> GraphState:
        out = _call(llm, MAPPER_PROMPT, {"topic": state["topic"], "material": state.get("material", "")})
        if out is None:  # stub: one concept per comma-separated item in `material`
            names = [n.strip() for n in state.get("material", state["topic"]).split(",") if n.strip()]
            out = {"concepts": [
                {"id": f"c{i}", "name": n, "prereqs": [f"c{i-1}"] if i else [], "rubric": f"core idea of {n}"}
                for i, n in enumerate(names)]}
        concepts = {c["id"]: c for c in out["concepts"]}
        return {
            "concepts": concepts,
            "belief": {cid: dict(B.DEFAULT_PRIOR) for cid in concepts},
            "probe_yield": dict(B.YIELD_PRIOR),
            "turns": 0, "listened_upto": 0, "compass": [],
        }
    return mapper


def make_listener(llm: LLM):
    def listener(state: GraphState) -> GraphState:
        new_text = state["student_text"][state.get("listened_upto", 0):]
        out = _call(llm, LISTENER_PROMPT, {"concepts": state["concepts"], "text": new_text})
        if out is None:  # stub: hedging words -> shaky signal on the first concept mentioned
            out = {"signals": []}
            for t in new_text:
                for cid, c in state["concepts"].items():
                    if c["name"].lower() in t.lower() and re.search(r"\b(guess|sort of|kinda|i think|maybe)\b", t, re.I):
                        out["signals"].append({"concept_id": cid, "obs": "right_unsure", "informative": True, "evidence": t})
        belief = {k: dict(v) for k, v in state["belief"].items()}
        diags: list[Diagnosis] = []
        for s in out["signals"]:
            belief[s["concept_id"]] = B.update(belief[s["concept_id"]], s["obs"], s["informative"])
            diags.append({**s, "probe_type": "listen", "root_cause": None})
        return {"belief": belief, "diagnoses": diags, "listened_upto": len(state["student_text"])}
    return listener


def make_prober(llm: LLM, top_k: int = 3):
    def prober(state: GraphState) -> GraphState:
        # only spend LLM calls on the most uncertain / most dangerous concepts
        ranked = sorted(state["belief"], key=lambda c: B.entropy(state["belief"][c]) + B.danger(state["belief"][c]), reverse=True)
        targets = [state["concepts"][c] for c in ranked[:top_k]]
        out = _call(llm, PROBER_PROMPT, {"targets": targets, "types": B.PROBE_TYPES})
        if out is None:
            out = {"probes": [
                {"concept_id": c["id"], "probe_type": t, "text": B.PROBE_TYPES[t].replace("X", c["name"])}
                for c in targets for t in B.PROBE_TYPES]}
        return {"candidates": [{**p, "eig": 0.0} for p in out["probes"]]}
    return prober


def selector(state: GraphState) -> GraphState:
    """Deterministic - no LLM. Picks the probe with max expected information gain."""
    scored: list[Probe] = []
    asked = set(state.get("asked", []))
    for p in state["candidates"]:
        if f"{p['concept_id']}:{p['probe_type']}" in asked:
            continue
        y = B.yield_mean(state["probe_yield"][p["probe_type"]])
        eig = B.expected_info_gain(state["belief"][p["concept_id"]], y)
        eig += 0.1 * B.danger(state["belief"][p["concept_id"]])  # tie-break toward unknown-unknowns
        scored.append({**p, "eig": round(eig, 4)})
    scored.sort(key=lambda p: p["eig"], reverse=True)
    best = scored[0] if scored else None
    return {"candidates": scored, "current_probe": best,
            "asked": [f"{best['concept_id']}:{best['probe_type']}"] if best else []}


def make_diagnoser(llm: LLM):
    def diagnoser(state: GraphState) -> GraphState:
        probe, ans = state["current_probe"], state["answer"] or {}
        concept = state["concepts"][probe["concept_id"]]
        out = _call(llm, DIAGNOSER_PROMPT, {"concept": concept, "probe": probe, "answer": ans})
        if out is None:  # stub
            text, conf = ans.get("text", "").strip(), int(ans.get("confidence", 3))
            if not text or text.lower() in {"idk", "i don't know", "no idea"}:
                obs = "blank"
            else:
                right = "wrong" not in text.lower()
                obs = f"{'right' if right else 'wrong'}_{'confident' if conf >= 4 else 'unsure'}"
            out = {"obs": obs, "informative": len(text.split()) >= 3 or obs == "blank",
                   "evidence": text[:200], "root_cause": None}
        cid = probe["concept_id"]
        belief = {k: dict(v) for k, v in state["belief"].items()}
        belief[cid] = B.update(belief[cid], out["obs"], out["informative"])
        if out.get("root_cause") in belief:  # upstream gap: reopen the prerequisite
            belief[out["root_cause"]] = dict(B.DEFAULT_PRIOR)
        # learn disclosure yield for this probe type (Brockbank: depth != disclosure)
        a, b = state["probe_yield"][probe["probe_type"]]
        yields = {**state["probe_yield"], probe["probe_type"]: (a + out["informative"], b + (not out["informative"]))}
        d: Diagnosis = {"concept_id": cid, "probe_type": probe["probe_type"], **out}
        return {"belief": belief, "probe_yield": yields, "diagnoses": [d],
                "turns": state.get("turns", 0) + 1, "answer": None}
    return diagnoser


def make_compass_writer(llm: LLM, threshold: float = 0.4):
    def compass_writer(state: GraphState) -> GraphState:
        gaps = []
        for cid, p in state["belief"].items():
            kind = max(("misconception", "unaware", "shaky"), key=lambda k: p[k])
            if p[kind] >= threshold or B.danger(p) >= threshold:
                ev = [d["evidence"] for d in state.get("diagnoses", []) if d["concept_id"] == cid]
                gaps.append({"concept": state["concepts"][cid], "kind": kind, "p": p, "evidence": ev})
        gaps.sort(key=lambda g: B.danger(g["p"]), reverse=True)  # unknown-unknowns first
        out = _call(llm, COMPASS_PROMPT, {"gaps": gaps})
        if out is None:
            tmpl = {"misconception": "I believe something about {n} - what exactly is wrong with how I'm thinking about it?",
                    "unaware": "What is {n}, and why does this topic need it?",
                    "shaky": "Which part of {n} am I actually unsure about - the what, the why, or the how?"}
            out = {"items": [{"concept_id": g["concept"]["id"], "kind": g["kind"],
                              "question": tmpl[g["kind"]].format(n=g["concept"]["name"]),
                              "evidence": "; ".join(g["evidence"])[:200]} for g in gaps]}
        items: list[CompassItem] = [{**i, "status": "proposed"} for i in out["items"]]
        return {"compass": items}
    return compass_writer
