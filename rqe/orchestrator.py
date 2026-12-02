"""Orchestrator. Phase 2: the question-preparation pipeline (D1). Phase 3 adds the session loop.

    system claims (ReferenceModel, hidden)
      -> QuestionGenerator: N candidates aimed at low-p claims
      -> Answerer: hidden answers  -> HiddenStore
      -> InfoGainScorer: per-candidate coverage, genericness, leakage (judged against SYSTEM claims only)
      -> greedy_select: 3-5 questions maximising marginal coverage of unknown claims
      -> leak gate (stronger model, strict): any pick whose text leaks is struck and selection reruns
      -> user-facing output: question text + section pointers, nothing else

The eval claims never enter this module (tested).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from .core.hidden import HiddenStore
from .core.leakage import TEO_CATEGORIES
from .core.scoring import Candidate, Pick, ScoringConfig, greedy_select
from .modes.paper.claims import ClaimSet
from .modes.paper.generator import answer_candidates, generate_candidates, judge_candidate, leak_gate
from .modes.paper.ingest import Paper
from .modes.paper.reference import extract_claims


@dataclass
class Prepared:
    picks: list[Pick]
    candidates: list[Candidate]
    claims: ClaimSet
    hidden: HiddenStore
    p_known: dict[str, float]

    def user_facing(self) -> str:
        """The ONLY text shown before attempts: questions and section pointers."""
        lines = []
        for i, pk in enumerate(self.picks, 1):
            secs = ", ".join(pk.candidate.anchors) or "the paper"
            lines.append(f"{i}. {pk.candidate.text} (see {secs})")
        return "\n".join(lines)


def prepare_questions(paper: Paper, *, clients, profile_text: str = "", notes: str = "",
                      p_known: dict[str, float] | None = None, seed: int = 0, claims: ClaimSet | None = None,
                      tags: dict | None = None) -> Prepared:
    cfg = clients.cfg
    sc = cfg.get("scoring", {})
    tags = tags or {}
    get = lambda role: clients.get(role).with_tags(**tags)  # noqa: E731

    claims = claims or extract_claims(paper, get("reference_model"))
    # Phase 4 replaces this flat prior with the LearnerModel's per-claim estimates.
    p = p_known or {c.id: sc.get("prior_p_known", 0.2) for c in claims.claims}

    n = min(cfg["caps"]["n_candidates"], cfg["caps"]["max_candidates"])
    gen = generate_candidates(paper, claims.claims, p, profile_text, notes, n, get("question_generator"), seed=seed)
    answers = answer_candidates(paper, [g.text for g in gen], get("answerer"))

    hidden = HiddenStore()
    title_abs = f"PAPER TITLE: {paper.title}\nABSTRACT: {paper.abstract}"
    scorer = get("scorer")
    cats = list(TEO_CATEGORIES)

    def judge(i):
        return judge_candidate(title_abs, claims.claims, gen[i].text, answers[i].answer, scorer, cats)

    with ThreadPoolExecutor(max_workers=sc.get("parallel", 8)) as ex:
        judgements = list(ex.map(judge, range(len(gen))))

    valid = {c.id for c in claims.claims}
    cands = []
    for i, (g, a, j) in enumerate(zip(gen, answers, judgements)):
        qid = f"Q{i + 1}"
        hidden.put(qid, a.answer, a.section_ids)
        cov = {x.claim_id: max(0.0, min(1.0, x.coverage)) for x in j.coverage if x.claim_id in valid}
        if not a.answerable_from_paper:
            cov = {}  # an unanswerable question teaches nothing from this paper
        cands.append(Candidate(id=qid, text=g.text, anchors=g.section_ids, qtype=g.qtype, coverage=cov,
                               generic=max(0.0, min(1.0, j.generic)),
                               leak=TEO_CATEGORIES.get(j.leak_category, "partial"),  # unknown label = assume leaky
                               meta={"leak_category": j.leak_category, "aimed_at": g.target_claim_ids}))

    scfg = ScoringConfig(lambda_generic=sc.get("lambda_generic", 0.5), min_k=sc.get("min_k", 3),
                         max_k=cfg["caps"]["final_k"], min_gain=sc.get("min_gain", 0.05),
                         leak_fallback_penalty=sc.get("leak_fallback_penalty", 0.2))
    targets = [c.to_target() for c in claims.claims]
    gate = get("checker")
    checked: dict[str, str] = {}
    # D3 for question text. The cheap scorer misses presuppositions ("why did X NOT help?"), so the final picks
    # get a strict second check. Leakers are marked, which removes them from the clean pool, and selection reruns.
    for _ in range(4):
        picks = greedy_select(cands, targets, p, scfg)
        todo = [pk.candidate for pk in picks if pk.candidate.id not in checked]
        if not todo:
            break
        for c, item in zip(todo, leak_gate(claims.claims, [c.text for c in todo], gate)):
            checked[c.id] = item.leak_category
            c.meta["gate"] = item.leak_category
            if TEO_CATEGORIES[item.leak_category] != "none":
                c.leak = TEO_CATEGORIES[item.leak_category]
        if all(TEO_CATEGORIES[checked[pk.candidate.id]] == "none" for pk in picks):
            break
    return Prepared(picks=picks, candidates=cands, claims=claims, hidden=hidden, p_known=p)
