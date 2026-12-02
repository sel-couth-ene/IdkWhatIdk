"""Phase 1 tests: ingest, cache, provider swap, reference model, baselines, eval harness. All offline."""

from __future__ import annotations

import json

import pytest
import yaml

from eval import conditions as C
from eval import run_eval
from rqe.config import Clients
from rqe.modes.paper.claims import ClaimSet
from rqe.modes.paper.ingest import ingest
from rqe.modes.paper.reference import EVAL_PROMPT, SYSTEM_PROMPT, extract_claims
from rqe.providers.base import LEDGER
from rqe.providers.mock import MockLLM

from .conftest import HANDLERS


# ------------------------------------------------------------------ ingest --

def test_ingest_finds_sections_pages_and_drops_references(paper_pdf):
    p = ingest(paper_pdf, paper_id="synthetic")
    titles = [s.title for s in p.sections]
    assert titles == ["Abstract", "Introduction", "Methods", "Results", "Discussion"]
    assert [s.id for s in p.sections] == ["S1", "S2", "S3", "S4", "S5"]
    assert "Brockbank, E. (2025)" not in p.render()           # reference list dropped
    assert p.abstract.startswith("We test whether deep questions")
    assert p.sections[-1].page_end >= 2                         # multi-page PDF, pages tracked
    assert all(s.page_start <= s.page_end for s in p.sections)
    assert "[S4 · Results · p." in p.render()
    assert p.title.startswith("Asking the Right Questions")


# ------------------------------------------------------- cache + providers --

def test_cache_hits_and_seed_is_part_of_key(clients, mock):
    c = clients.get("judge")
    msgs = [{"role": "user", "content": "hello"}]
    a, _ = c.complete_text(msgs, seed=0)
    n = len(mock.calls)
    b, _ = c.complete_text(msgs, seed=0)
    assert a == b and len(mock.calls) == n                      # served from disk
    c.complete_text(msgs, seed=1)
    assert len(mock.calls) == n + 1                             # new seed = new sample


def test_roles_can_be_swapped_per_role(cfg):
    a, b = MockLLM(dict(HANDLERS), model="A"), MockLLM(dict(HANDLERS), model="B")
    cl = Clients(cfg, override={"judge": b, "*": a})
    assert cl.get("judge").model == "B" and cl.get("answerer").model == "A"


def test_unknown_provider_is_a_config_error(cfg):
    cfg["roles"]["judge"]["provider"] = "nope"
    with pytest.raises(ValueError, match="unknown provider"):
        Clients(cfg).get("judge")


# --------------------------------------------------------- reference model --

def test_reference_model_reasks_once_on_invalid_claims(paper_pdf, cfg):
    p = ingest(paper_pdf)
    good = HANDLERS["ClaimSet"]
    state = {"n": 0}

    def flaky(m, s, seed):
        state["n"] += 1
        out = good(m, s, seed)
        if state["n"] == 1:
            out["claims"] = out["claims"][:4]                   # too few -> must be re-asked
        return out

    mock = MockLLM({**HANDLERS, "ClaimSet": flaky})
    cs = extract_claims(p, Clients(cfg, override=mock).get("reference_model"))
    assert state["n"] == 2 and 10 <= len(cs.claims) <= 15
    assert "need 10-15 claims" in mock.calls[-1]["messages"][-1]["content"]


def test_system_and_eval_claims_use_different_prompts_and_models(paper_pdf, cfg, mock):
    p = ingest(paper_pdf)
    cl = Clients(cfg, override=mock)
    extract_claims(p, cl.get("reference_model"))
    extract_claims(p, cl.get("eval_reference"), eval_side=True)
    systems = [c["system"] for c in mock.calls if c["schema"] == "ClaimSet"]
    assert systems[0].startswith(SYSTEM_PROMPT) and systems[1].startswith(EVAL_PROMPT)
    assert cfg["roles"]["eval_reference"]["model"] != cfg["roles"]["reference_model"]["model"]


# --------------------------------------------------------------- baselines --

def test_b0_prompt_is_the_exact_plain_request():
    assert C.load_prompt("b0").startswith(
        "Here is a paper and my notes. List the 5 questions I should answer to understand this paper, "
        "most important first.")


def test_baselines_get_identical_paper_notes_profile_and_survive_braces(paper_pdf, clients, mock):
    p = ingest(paper_pdf)
    p.sections[0].text += " a {weird} {paper} brace"
    prof = run_eval.load_profile("default")
    for name in ("b0", "b1"):
        C.run_baseline(name, p, "my notes!", prof, 0, clients.get("baseline"), clients.get("judge"))
    sent = [c["messages"][0]["content"] for c in mock.calls if c["schema"] == "text"]
    assert all(p.render() in s for s in sent)                   # same paper text, byte for byte
    assert all("my notes!" in s for s in sent)
    assert C.profile_text(prof) in sent[1]                      # B1 gets the learner profile


# ------------------------------------------------------------ eval harness --

def _run(clients, tmp_path, monkeypatch, paper_pdf, name="run"):
    papers = {"papers": [{"id": "synthetic", "url": "x", "pdf": str(paper_pdf), "split": "dev", "notes": None}]}
    monkeypatch.setattr(run_eval, "load_papers", lambda ids, final: papers["papers"])
    return run_eval.run(clients=clients, out_dir=tmp_path / name)


def test_eval_harness_end_to_end_and_deterministic(clients, cfg, tmp_path, monkeypatch, paper_pdf):
    r1 = _run(clients, tmp_path, monkeypatch, paper_pdf, "r1")
    c = r1["papers"]["synthetic"]["conditions"]
    assert set(c) == {"abstract_only", "full_paper", "b0", "b1", "system"}
    for cond in ("b0", "b1"):
        assert c[cond]["understanding"] is not None and c[cond]["coverage"] is not None
        assert c[cond]["generic_rate"]["mean"] == pytest.approx(0.2)     # mock marks 1 of 5 generic
        assert c[cond]["leak_rate"]["mean"] == 0
        assert len(c[cond]["rows"]) == cfg["caps"]["seeds"]
    assert c["abstract_only"]["coverage"] is None                         # no questions -> no M2-M4
    assert c["full_paper"]["coverage"] is None and c["full_paper"]["understanding"] is not None
    # deterministic: a fresh client stack over a fresh cache gives the same numbers
    cfg2 = {**cfg, "paths": {**cfg["paths"], "cache_dir": str(tmp_path / "cache2")}}
    r2 = _run(Clients(cfg2, override=MockLLM(dict(HANDLERS))), tmp_path, monkeypatch, paper_pdf, "r2")
    strip = lambda r: json.dumps({k: v for k, v in r["papers"].items()}, sort_keys=True)  # noqa: E731
    assert strip(r1) == strip(r2)
    assert (tmp_path / "r1" / "summary.md").exists()


def test_judges_are_blind_to_condition(clients, mock, tmp_path, monkeypatch, paper_pdf):
    _run(clients, tmp_path, monkeypatch, paper_pdf)
    judged = [c for c in mock.calls if c["schema"] in ("CoverageJudgement", "GenericJudgement", "LeakRaw")]
    assert judged
    for c in judged:
        blob = (c["system"] or "") + json.dumps(c["messages"])
        for label in ("b0", "b1", "abstract_only", "baseline", "B1", "B0"):
            assert label not in blob


def test_eval_claims_not_system_claims_are_the_rubric(clients, mock, tmp_path, monkeypatch, paper_pdf):
    _run(clients, tmp_path, monkeypatch, paper_pdf)
    for c in mock.calls:
        if c["schema"] in ("CoverageJudgement", "LeakRaw"):
            assert "eval claim" in c["messages"][0]["content"] and "sys claim" not in c["messages"][0]["content"]


def test_cost_is_reported_per_condition(clients, tmp_path, monkeypatch, paper_pdf):
    r = _run(clients, tmp_path, monkeypatch, paper_pdf)
    c = r["papers"]["synthetic"]["conditions"]
    assert c["b1"]["cost_generate"]["calls"] > 0
    assert c["abstract_only"]["cost_generate"]["calls"] == 0


def test_held_out_papers_refused_without_final(tmp_path, monkeypatch):
    monkeypatch.setattr(yaml, "safe_load", lambda _t: {"papers": [{"id": "h", "split": "held_out"}]})
    with pytest.raises(SystemExit, match="held-out"):
        run_eval.load_papers(None, final=False)
