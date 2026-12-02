"""Shared fixtures: a synthetic paper PDF and a MockLLM that answers every schema the code uses."""

from __future__ import annotations

import copy
import re

import pytest

from rqe.config import Clients, load_config
from rqe.providers.mock import MockLLM, stable_int

SECTIONS = [
    ("Abstract", "We test whether deep questions help people learn about strangers. " * 6),
    ("Introduction", "People actively probe others with questions. Prior work found intuitions about good questions. " * 8),
    ("Methods", "Two studies on Prolific with 750 participants. Dyads chatted for ten minutes in free chat, "
                "deep question, or small talk conditions and predicted partner Big Five scores. " * 8),
    ("Results", "Free chat beat the typical-person baseline with posterior probability 0.981. Deep questions did "
                "not beat small talk; RMSE was flat across conditions. Partner chattiness predicted accuracy. " * 8),
    ("Discussion", "Deep questions may only be as good as the disclosures they elicit. Limitations include text chat "
                   "and a ten minute window. " * 8),
    ("References", "Brockbank, E. (2025). Some prior paper. Journal of Things. " * 4),
]


def make_pdf(path, sections=SECTIONS):
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    y = 72
    page.insert_text((72, y), "Asking the Right Questions in Synthetic Form", fontsize=18)
    y += 40
    for title, body in sections:
        if y > 650:
            page, y = doc.new_page(), 72
        page.insert_text((72, y), title, fontsize=13, fontname="hebo")
        y += 22
        words, line = body.split(), ""
        for w in words:
            if len(line) + len(w) > 85:
                page.insert_text((72, y), line, fontsize=10)
                y += 13
                line = ""
                if y > 760:
                    page, y = doc.new_page(), 72
            line += w + " "
        page.insert_text((72, y), line, fontsize=10)
        y += 26
    doc.save(path)
    return path


def _claims(messages, system, seed):
    sids = sorted(set(re.findall(r"\[(S\d+) ·", system or "")))
    cats = ["research_question", "hypothesis", "hypothesis", "design", "design", "result", "result",
            "surprising_result", "interpretation", "interpretation", "limitation", "limitation"]
    tag = "eval" if "grading rubric" in (system or "") else "sys"
    return {"claims": [{"id": f"K{i + 1}", "text": f"{tag} claim {i + 1} about {c}", "category": c,
                        "importance": 1 + i % 3, "section_id": sids[min(i, len(sids) - 1)]}
                       for i, c in enumerate(cats)]}


def _baseline_text(messages, system, seed):
    n = 5
    return "\n".join(f"{i + 1}. Mock question {i + 1} seed {seed} about the conditions? (see S{2 + i % 4})"
                     for i in range(n))


def _extract(messages, system, seed):
    raw = messages[-1]["content"]
    qs = re.findall(r"^\d+\.\s*(.+?)\s*\(see (S\d+)\)\s*$", raw, flags=re.M)
    return {"questions": [{"text": t, "section_ids": [s]} for t, s in qs]}


def _coverage(messages, system, seed):
    text = messages[-1]["content"]
    ids = re.findall(r"^(K\d+) \(weight", text, flags=re.M)
    body = text.split("TEXT TO GRADE:")[-1]
    return {"scores": [{"claim_id": k, "coverage": [0, 0.5, 1][stable_int(k, body) % 3]} for k in ids]}


def _generic(messages, system, seed):
    n = len(re.findall(r"^\d+\. ", messages[-1]["content"].split("QUESTIONS:")[-1], flags=re.M))
    return {"items": [{"index": i, "generic": i == 0} for i in range(n)]}


def _leak(messages, system, seed):
    n = int(re.search(r"(\d+) items\)", messages[-1]["content"]).group(1))
    item = {"category": "No substantive reveal", "reason": "mock"}
    return {"overall": item, "per_question": [item] * n}


def _gen(messages, system, seed):
    msg = messages[-1]["content"]
    ids = re.findall(r"^(K\d+) \[", msg, flags=re.M)
    n = int(re.search(r"Write (\d+) candidates", msg).group(1))
    types = ["result", "clarification", "mechanism", "design_choice", "falsification", "connection"]
    return {"questions": [{"text": f"Candidate {i} (seed {seed}) about {ids[i % len(ids)]}?", "qtype": types[i % 6],
                           "section_ids": ["S3"], "target_claim_ids": [ids[i % len(ids)]]} for i in range(n)]}


def _hidden_answers(messages, system, seed):
    qs = re.findall(r"^(\d+)\. (.+)$", messages[-1]["content"], flags=re.M)
    return {"answers": [{"index": int(i), "answer": f"HIDDEN-ANSWER-{i}: the secret finding for {q[:30]}",
                         "section_ids": ["S4"], "answerable_from_paper": True} for i, q in qs]}


def _cand_judge(messages, system, seed):
    msg = messages[-1]["content"]
    ids = re.findall(r"^(K\d+): ", msg, flags=re.M)
    target = re.search(r"about (K\d+)\?", msg)
    t = target.group(1) if target else None
    leak = "Answer revealed without full explanation" if "Candidate 1 " in msg else "No substantive reveal"
    best = "Candidate 2 " in msg  # most attractive candidate: the leak gate must strike it
    return {"coverage": [{"claim_id": k, "coverage": 1.0 if (k == t or best) else 0.1} for k in ids],
            "generic": 0.0, "leak_category": leak}


def _gate(messages, system, seed):
    qs = re.findall(r"^(\d+)\. (.+)$", messages[-1]["content"].split("QUESTIONS:")[-1], flags=re.M)
    return {"items": [{"index": int(i), "reason": "mock",
                       "leak_category": "Key mechanism disclosure" if "Candidate 2 " in q else "No substantive reveal"}
                      for i, q in qs]}


HANDLERS = {
    "GateResult": _gate,
    "GenQuestions": _gen,
    "HiddenAnswers": _hidden_answers,
    "CandidateJudgement": _cand_judge,
    "ClaimSet": _claims,
    "text": _baseline_text,
    "Extracted": _extract,
    "Answer": lambda m, s, seed: {"answer": f"Mock answer to: {m[-1]['content'][:60]}", "section_ids": ["S3"],
                                  "answerable_from_paper": True},
    "CoverageJudgement": _coverage,
    "GenericJudgement": _generic,
    "LeakRaw": _leak,
    "Explanation": lambda m, s, seed: {"explanation": f"Five sentences, seed {seed}, studied "
                                                      f"{m[-1]['content'].count('Q: ')} questions."},
}


@pytest.fixture
def paper_pdf(tmp_path):
    return make_pdf(tmp_path / "paper.pdf")


@pytest.fixture
def cfg(tmp_path):
    c = copy.deepcopy(load_config())
    c["paths"]["cache_dir"] = str(tmp_path / "cache")
    c["paths"]["runs_dir"] = str(tmp_path / "runs")
    c["caps"]["seeds"] = 2
    return c


@pytest.fixture
def mock():
    return MockLLM(dict(HANDLERS))


@pytest.fixture
def clients(cfg, mock):
    return Clients(cfg, override=mock)
