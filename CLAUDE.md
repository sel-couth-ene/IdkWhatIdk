# Right Question Engine (rqe): rules for every session

Mode 1 = "read a research paper": give the student the 3-5 questions they most need to answer.
**Questions, never answers.** Keep the shared core reusable for later modes (e.g. office-hours prep).

## The bar: beat one message to Claude
Baseline to beat: one message saying "list the 5 questions I should answer to understand this paper".
The fair opponent is **B1** (`eval/baselines/b1.md`), the best single prompt we can write. Beating only B0 doesn't count.
Every feature must do something one message can't. All four differentiators are required:

- **D1. Tested, not guessed.** Generate many candidate questions, answer each with a hidden
  answerer, measure how far each answer advances the paper's key claims, and rank by that
  (expected gain = Σ w_k·(1−p_k)·coverage_k, minus genericness, leakage and redundancy penalties;
  greedy set selection). One message only guesses which questions are good.
- **D2. Knows me, not just the paper.** A learner model persists across papers and sessions
  (`~/.rqe/learner.db`), so question choice reflects the student's actual gaps.
- **D3. Withholding is enforced.** Answers live in a hidden store. The student never sees one until
  they have attempted the question AND typed `reveal`. Enforced in code and tested, not requested in
  a prompt (Teo et al.: LLMs over-assist).
- **D4. Measures whether I'm improving.** Log the student's own questions and explanation scores
  over time. The goal is that they need the tool less.

**Honesty rule for components:** if a component could be matched by one well-written prompt, say so
in a code comment ("Single-prompt check: ...") and in `docs/PROGRESS.md`. Don't hide it.

## Evaluation rules (do not break)
- Measuring stick before engine: baselines and eval harness exist first; the system is compared on the same harness.
- Primary metric = simulated-learner understanding (metric 1), ≥5 seeds, mean ± sd.
- The judge scores against **eval claims** (role `eval_reference`, different model and prompt). The system
  only ever sees its own **system claims**. Never let eval claims reach system code.
- Judges are blind: no condition labels in judge prompts, and shuffled order (tested).
- Same paper text (`Paper.render()`), notes and profile for every condition.
- Report cost ($, tokens) and latency per condition. If the system costs 30x for +2%, say so.
- Held-out papers (`split: held_out`) are never tuned on; running them needs `--final` and is logged.
- Metrics are frozen in `eval/METRICS_CHANGELOG.md`. Any change is logged there with the reason.
- `eval/RESULTS.md` holds real numbers only, including where B1 wins. Never fabricate or "illustrate" numbers.

## Layout
- `rqe/providers/`: `LLMClient` interface (`complete(messages, schema) -> pydantic`), Anthropic impl,
  disk cache (every call cached by hash of prompt + model + seed), mock for tests. Models per role in `config.yaml`.
- `rqe/core/`: mode-agnostic core (Target, LearnerProfile; later LearnerModel, InfoGainScorer, Orchestrator).
- `rqe/modes/paper/`: mode-specific (PaperIngest, claim schema, ReferenceModel).
- `eval/`: baselines, conditions, metrics, runner, papers.yaml, profiles, RESULTS.md, HUMAN_PROTOCOL.md.
- `tests/`: pytest with `MockLLM`, offline.
- `idkwhatidk/`, `docs/ARCHITECTURE.md`, `scripts/`: the earlier LangGraph prototype (design reference, superseded by `rqe/`).

## Work plan (stop at each ✋ and check in with the user)
1. Scaffold, PaperIngest, ReferenceModel, B0/B1, simulated-learner eval, metrics 1-4 on baselines. ✋ baseline numbers + Brockbank claims
2. QuestionGenerator, Answerer, InfoGainScorer, greedy selection; eval vs baselines. ✋
3. Orchestrator session loop, withholding, hint ladder, ComprehensionChecker, withholding test. ✋ live session
4. LearnerModel persistence, ConfusionDetector, personalisation metric, ProgressTracker; full eval + RESULTS.md. ✋

## Commands
```bash
pip install -e ".[dev]"
python -m pytest -q
rqe ingest eval/papers/brockbank2026asking.pdf      # see sections
rqe eval --papers brockbank2026 --conditions abstract_only,b0,b1
```
