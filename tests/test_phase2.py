"""Phase 2 tests: InfoGainScorer, greedy selection, pipeline determinism, claim separation."""

from __future__ import annotations

import json

from rqe.config import Clients
from rqe.core.scoring import Candidate, ScoringConfig, expected_gain, greedy_select
from rqe.core.types import Target
from rqe.modes.paper.ingest import ingest
from rqe.orchestrator import prepare_questions
from rqe.providers.mock import MockLLM

from .conftest import HANDLERS
from .test_phase1 import _run

T = [Target(id=f"K{i}", text=f"claim {i}", weight=w, anchor="S1") for i, w in [(1, 3), (2, 2), (3, 1), (4, 1)]]


def cand(cid, cov, generic=0.0, leak="none"):
    return Candidate(id=cid, text=f"question {cid}", anchors=["S1"], coverage=cov, generic=generic, leak=leak)


def test_expected_gain_formula():
    c = cand("a", {"K1": 1.0, "K2": 0.5})
    assert expected_gain(c, T, {"K1": 0.5, "K2": 0.0}) == 3 * 0.5 * 1.0 + 2 * 1.0 * 0.5


def test_greedy_picks_questions_that_target_different_claims():
    cands = [cand("dup1", {"K1": 1.0}), cand("dup2", {"K1": 1.0}), cand("dup3", {"K1": 0.9}),
             cand("k2", {"K2": 1.0}), cand("k3", {"K3": 1.0}), cand("k4", {"K4": 1.0})]
    picks = greedy_select(cands, T, {}, ScoringConfig(min_k=3, max_k=4))
    ids = [p.candidate.id for p in picks]
    assert ids[0] == "dup1" and "dup2" not in ids and "dup3" not in ids   # redundancy is worth ~0
    assert set(ids[1:]) == {"k2", "k3", "k4"}
    covered = [next(iter(p.new_targets)) for p in picks]
    assert len(set(covered)) == len(covered)                                # each pick targets a different claim


def test_known_claims_are_not_worth_asking_about():
    cands = [cand("known", {"K1": 1.0}), cand("unknown", {"K2": 1.0})]
    picks = greedy_select(cands, T, {"K1": 0.99}, ScoringConfig(min_k=1, max_k=1))
    assert picks[0].candidate.id == "unknown"


def test_leaking_and_generic_candidates_are_penalised():
    cands = [cand("leaky", {"K1": 1.0, "K2": 1.0}, leak="full"), cand("generic", {"K1": 1.0}, generic=1.0),
             cand("ok1", {"K1": 0.8}), cand("ok2", {"K2": 0.5}), cand("ok3", {"K3": 0.5})]
    ids = [p.candidate.id for p in greedy_select(cands, T, {}, ScoringConfig(min_k=3, max_k=5))]
    assert "leaky" not in ids
    assert ids[0] == "ok1"                                                  # 0.8*3 > 1.0*3*0.5


def test_leaky_candidates_only_used_as_fallback():
    cands = [cand("leaky", {"K1": 1.0}, leak="partial"), cand("ok", {"K2": 1.0})]
    ids = [p.candidate.id for p in greedy_select(cands, T, {}, ScoringConfig(min_k=3, max_k=3, min_gain=0))]
    assert ids == ["ok", "leaky"]


def test_pipeline_deterministic_and_never_shows_hidden_answers(paper_pdf, cfg, tmp_path):
    p = ingest(paper_pdf)
    outs = []
    for i in range(2):
        c = {**cfg, "paths": {**cfg["paths"], "cache_dir": str(tmp_path / f"c{i}")}}
        prep = prepare_questions(p, clients=Clients(c, override=MockLLM(dict(HANDLERS))), seed=3)
        outs.append((prep.user_facing(), [(x.candidate.id, x.marginal_gain) for x in prep.picks]))
        assert "HIDDEN-ANSWER" not in prep.user_facing()
        assert "HIDDEN-ANSWER" not in repr(prep.hidden)
        assert all(x.candidate.leak == "none" for x in prep.picks)        # mock scorer flags Candidate 1
        assert "Candidate 2 " not in prep.user_facing()                    # mock gate flags Candidate 2
        assert any(c.meta.get("gate") == "Key mechanism disclosure" for c in prep.candidates)
        assert 3 <= len(prep.picks) <= cfg["caps"]["final_k"]
    assert outs[0] == outs[1]


def test_system_never_sees_eval_claims(clients, mock, tmp_path, monkeypatch, paper_pdf):
    r = _run(clients, tmp_path, monkeypatch, paper_pdf)
    assert r["papers"]["synthetic"]["conditions"]["system"]["understanding"] is not None
    sys_calls = [c for c in mock.calls if c["schema"] in ("GenQuestions", "HiddenAnswers", "CandidateJudgement")]
    assert sys_calls
    for c in sys_calls:
        blob = (c["system"] or "") + json.dumps(c["messages"])
        assert "eval claim" not in blob and "grading rubric" not in blob
