"""`rqe eval`: run conditions x papers x seeds, compute metrics 1-4, report mean ± sd and cost.

Pipeline per (paper, condition, seed):
  generate question set -> eval answerer answers each question from the paper
  -> metric 2 coverage, 3 genericness, 4 leakage (judge, blind)
  -> metric 1: simulated student (abstract + profile + Q/A) writes 5 sentences -> judge vs eval claims

Generation cost (what a student would pay) is reported separately from eval cost (answering/judging).
"""

from __future__ import annotations

import datetime as dt
import json
import statistics
from pathlib import Path

import yaml

from rqe.config import ROOT, Clients, load_config
from rqe.core.types import LearnerProfile
from rqe.modes.paper.claims import ClaimSet
from rqe.modes.paper.ingest import Paper, ingest
from rqe.modes.paper.reference import extract_claims
from rqe.providers.base import LEDGER

from . import conditions as C
from . import metrics as M

EVAL_DIR = Path(__file__).parent
CONDITIONS = ("abstract_only", "full_paper", "b0", "b1", "system")


def load_papers(ids: list[str] | None, final: bool) -> list[dict]:
    entries = yaml.safe_load((EVAL_DIR / "papers.yaml").read_text())["papers"]
    if ids:
        entries = [e for e in entries if e["id"] in ids]
    held = [e["id"] for e in entries if e.get("split") == "held_out"]
    if held and not final:
        raise SystemExit(f"refusing to run held-out papers {held} without --final (never tune on held-out)")
    if held:
        with open(EVAL_DIR / "HELD_OUT_LOG.md", "a") as f:
            f.write(f"- {dt.datetime.now().isoformat(timespec='seconds')}: --final run on {held}\n")
    return entries


def load_profile(name: str) -> LearnerProfile:
    return LearnerProfile(**yaml.safe_load((EVAL_DIR / "profiles" / f"{name}.yaml").read_text()))


def _paper(entry: dict) -> Paper | None:
    pdf = ROOT / entry["pdf"]
    if not pdf.exists():
        print(f"[skip] {entry['id']}: PDF not found at {entry['pdf']} (download from {entry['url']})")
        return None
    return ingest(pdf, paper_id=entry["id"])


def _sd(xs: list[float]) -> float:
    return statistics.stdev(xs) if len(xs) > 1 else 0.0


def run(paper_ids: list[str] | None = None, conds: tuple[str, ...] = CONDITIONS, seeds: int | None = None,
        profile: str = "default", clients: Clients | None = None, final: bool = False,
        out_dir: Path | None = None) -> dict:
    clients = clients or Clients(load_config())
    cfg = clients.cfg
    seeds = min(seeds or cfg["caps"]["seeds"], cfg["caps"]["max_seeds"])
    prof = load_profile(profile)
    run_dir = out_dir or ROOT / cfg["paths"]["runs_dir"] / dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    LEDGER.records.clear()

    results: dict = {"profile": profile, "seeds": seeds, "papers": {}}
    for entry in load_papers(paper_ids, final):
        paper = _paper(entry)
        if paper is None:
            continue
        pid = paper.paper_id
        notes = (ROOT / entry["notes"]).read_text() if entry.get("notes") else ""
        (run_dir / f"{pid}.paper.txt").write_text(paper.render())

        ev = lambda role, **t: clients.get(role).with_tags(paper=pid, phase="eval", **t)  # noqa: E731
        sys_claims = extract_claims(paper, clients.get("reference_model").with_tags(paper=pid, phase="system"),
                                    out_dir=run_dir)
        eval_claims: ClaimSet = extract_claims(paper, ev("eval_reference"), eval_side=True, out_dir=run_dir)
        claims = eval_claims.claims

        per_cond: dict = {}
        for cond in conds:
            rows = []
            for seed in range(seeds):
                gen_tags = dict(paper=pid, phase="generate", condition=cond)
                if cond == "abstract_only":
                    qs = C.abstract_only()
                elif cond == "full_paper":
                    qs = C.full_paper()
                elif cond == "system":
                    qs = C.run_system(paper, notes, prof, seed, clients, sys_claims, gen_tags)
                else:
                    qs = C.run_baseline(cond, paper, notes, prof, seed,
                                        clients.get("baseline").with_tags(**gen_tags),
                                        clients.get("judge").with_tags(**gen_tags, stage="extract"))
                answers = M.eval_answers(paper, qs.questions, ev("eval_answerer"))
                row = {"seed": seed, "questions": [q.model_dump() for q in qs.questions],
                       "user_facing": qs.user_facing, "answers": [a.model_dump() for a in answers]}
                if qs.questions:
                    cov = M.question_set_coverage(claims, qs.questions, answers, ev("judge", m="coverage"))
                    gen = M.genericness(paper, qs.questions, ev("judge", m="generic"))
                    leak = M.leakage(claims, qs.questions, qs.user_facing, ev("judge", m="leak"))
                    row.update(coverage=M.weighted_coverage(claims, cov), coverage_by_claim=cov,
                               generic_rate=sum(gen) / len(gen), generic=gen,
                               leak_overall=leak.overall, leak_per_question=leak.per_question,
                               leak_categories=leak.categories, leak_overall_category=leak.overall_category,
                               leak_rate=sum(l != "none" for l in leak.per_question) / len(leak.per_question))
                expl = M.simulated_learner(paper, prof, qs.questions, answers, ev("sim_student", condition_seed=seed),
                                           seed=seed, full_paper=(cond == "full_paper"))
                ecov = M.judge_coverage(claims, expl, ev("judge", m="understanding"))
                row.update(explanation=expl, understanding=M.weighted_coverage(claims, ecov),
                           understanding_by_claim=ecov)
                rows.append(row)

            def agg(key):
                xs = [r[key] for r in rows if key in r]
                return {"mean": round(statistics.mean(xs), 2), "sd": round(_sd(xs), 2)} if xs else None

            per_cond[cond] = {
                "understanding": agg("understanding"), "coverage": agg("coverage"),
                "generic_rate": agg("generic_rate"), "leak_rate": agg("leak_rate"),
                "leak_overall": [r.get("leak_overall") for r in rows],
                "cost_generate": LEDGER.summary(paper=pid, phase="generate", condition=cond),
                "rows": rows,
            }
        results["papers"][pid] = {"system_claims": sys_claims.model_dump()["claims"],
                                  "eval_claims": eval_claims.model_dump()["claims"], "conditions": per_cond,
                                  "cost_eval": LEDGER.summary(paper=pid, phase="eval")}

    (run_dir / "results.json").write_text(json.dumps(results, indent=2))
    (run_dir / "ledger.jsonl").write_text("\n".join(json.dumps(r) for r in LEDGER.dump()))
    (run_dir / "summary.md").write_text(summary_md(results))
    results["run_dir"] = str(run_dir)
    return results


def _fmt(a) -> str:
    return "—" if a is None else f"{a['mean']:.1f} ± {a['sd']:.1f}"


def summary_md(results: dict) -> str:
    lines = [f"Profile: `{results['profile']}` · seeds: {results['seeds']}", "",
             "| paper | condition | understanding % (M1) | question-set coverage % (M2) | generic rate (M3) | leak rate (M4) | worst leak | gen $ | gen latency s |",
             "|---|---|---|---|---|---|---|---|---|"]
    for pid, p in results["papers"].items():
        for cond, c in p["conditions"].items():
            gr = c["generic_rate"]
            lr = c["leak_rate"]
            worst = max((x for x in c["leak_overall"] if x), key=["none", "partial", "full"].index, default="—")
            g = c["cost_generate"]
            lines.append(f"| {pid} | {cond} | {_fmt(c['understanding'])} | {_fmt(c['coverage'])} | "
                         f"{'—' if gr is None else f'{gr['mean']:.2f}'} | {'—' if lr is None else f'{lr['mean']:.2f}'} | "
                         f"{worst} | {g['cost_usd'] / max(results['seeds'], 1):.4f} | {g['latency_s'] / max(results['seeds'], 1):.1f} |")
        e = p["cost_eval"]
        lines.append(f"| {pid} | *(eval overhead, all conditions)* | | | | | | {e['cost_usd']:.4f} | |")
    lines += ["", "gen $ and latency are per question set (one seed), i.e. what a student would pay per paper."]
    return "\n".join(lines)
