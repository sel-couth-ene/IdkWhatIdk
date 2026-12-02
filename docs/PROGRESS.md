# Progress notes

## Phase 1: measuring stick (2026-12-02). Code done; real numbers blocked

### Built
- `rqe/providers/`: `LLMClient` interface, `AnthropicClient` (structured outputs via `beta.messages.parse`
  streaming, effort per role, server-side refusal fallback, the paper cached in the system prompt),
  `CachedClient` (disk cache keyed by sha256 of provider + model + settings + prompt + schema + seed),
  `Ledger` (tokens, $ and latency per call, tagged by paper/condition/phase), `MockLLM`.
- `rqe/modes/paper/ingest.py`: PaperIngest. PyMuPDF with font-size heading detection, pdfplumber fallback;
  sections get ids S1..Sn and page ranges; the reference list is dropped.
- `rqe/modes/paper/reference.py`: ReferenceModel. Two separate instances: system claims (Sonnet) and
  eval claims (Opus, rubric-style prompt). Validated (10-15 claims, all categories, real section ids), with one
  corrective re-ask.
- `eval/baselines/b0.md`, `b1.md`: the exact prompts. `eval/conditions.py`: abstract_only floor, B0, B1.
- `eval/metrics.py`: metrics 1-4, blind judges. `eval/run_eval.py` + `rqe eval`: seeds, mean ± sd,
  generation cost separated from eval cost, held-out guard.
- 13 offline tests (`python -m pytest -q`).

### Decisions worth checking
- **Eval claims ≠ system claims.** The task says the judge scores against "the hidden claims". If those were
  the same claims the InfoGainScorer optimises, the system would be graded on its own answer key while B1 is not,
  so any win over B1 would be partly rigged. So the judge's rubric comes from a different model (Opus) with a
  different prompt, and the system never sees it (tested).
- **Added an `abstract_only` floor** so "+X%" has a zero point: how much do questions help at all?
- **B0/B1 run on the same model as the system's generator** (Sonnet 5.5): the comparison is prompt vs pipeline,
  not model vs model.
- **Seeds** resample both the question set and the student. Temperature is gone on current models, so a seed
  is a cache-key component that gives an independent default-sampler draw.

### Single-prompt check (D-rule)
- PaperIngest: a model could section a PDF itself. It's done in code for identical inputs across conditions, not as a differentiator.
- ReferenceModel: claim extraction alone is matchable by one prompt. Its value is that it's hidden and used for scoring (D1).
- B1 already asks for brainstorm-15-then-select, i.e. D1 *simulated* in one prompt. Phase 2 must beat that,
  not a strawman.

### Real-API smoke test (2026-12-02): synthetic paper, 1 seed. NOT a result
Ran the whole harness against the real API on the ~1.5k-token synthetic test PDF (`tests/conftest.py`).
Purpose: check that every call works end to end. The paper is fake and repetitive, so its scores mean nothing.
- All 28 calls succeeded: structured outputs validated, 12 system claims, 13 eval claims. Total cost $0.15.
- Most of the cost is the Opus eval answerer ($0.08 of $0.15). Judging on Haiku cost $0.005.
- Sanity check on metric 4: B0's output was coded `full` leakage on all 5 questions, and that's correct. Plain
  Claude wrote the answers right under the questions ("The reported answer is no: RMSE was flat…"), which is
  Teo's over-assistance in miniature. B1's leaks were coded partial on 2 of 5 questions, also correct: those
  question stems presupposed the interpretation.
- Latency: calls are sequential, so ~2 min for one seed. Parallelising the eval calls is a Phase 2 nice-to-have.

### Blocked (needs the user)
1. ~~No API key~~: key provided 2026-12-02 (session only; not stored in the repo).
2. Network policy blocks `cicl.stanford.edu`, `arxiv.org` and `escholarship.org`. The PDFs can't be fetched, and
   the held-out CogSci papers can't be chosen from here.
3. PaperIngest is tested only on a synthetic single-column PDF. CogSci papers are two-column; heading
   detection needs checking on the real PDFs (`rqe ingest <pdf>` prints the sections).

## Phase 2: the engine (2026-12-02)

### Built
- `rqe/core/scoring.py` (shared core): `expected_gain`, `greedy_select` (marginal coverage of unknown claims,
  genericness penalty, leakage as a constraint with fallback only if fewer than min_k clean candidates).
- `rqe/modes/paper/generator.py`: QuestionGenerator (15 typed candidates aimed at low-p claims), hidden Answerer
  (one call for all candidates), per-candidate scorer judgement on Haiku (coverage per system claim, genericness, Teo
  leak category), and the **leak gate**.
- `rqe/orchestrator.py: prepare_questions`. `rqe/core/hidden.py`: HiddenStore (its repr never prints answers).
- Eval: the `system` condition, a `full_paper` ceiling, and B1 v2 (METRICS_CHANGELOG v3).
- 23 offline tests, including greedy diversity, a known-claim penalty, leak exclusion, determinism, and a check that
  the system never sees eval claims.

### Found while building
- On the first real run (Brockbank seed 0), the Haiku scorer coded *"What explanations do the authors offer for why deep
  questions did not improve accuracy…"* as no leakage. It's a presupposition leak. Fix: a strict **leak gate** on
  the final picks with the stronger `checker` model (Sonnet). A leaking pick is struck and the selection reruns.
  On that run it struck 5 of 9 checked candidates. That counts as development on a dev paper; held-out papers
  still aren't chosen.

### Single-prompt check (D-rule)
- QuestionGenerator: about the same as B1 without the final pick. Matchable by one prompt; its job is volume and variety.
- Answerer: matchable by one prompt. The value is that answers are hidden and used for measurement.
- InfoGainScorer + greedy selection: **not** matchable. B1 v2 asks the model to imagine coverage; here answers are
  generated and coverage is judged per claim and summed.
- Leak gate: a single prompt can be *told* not to leak (B1 is), but it can't check its own output before you see it.
  That step makes D3 for question text an enforced check rather than a request.
- Cost: about $0.15 and 30 s per paper for the system, against about $0.03 and 10 s for a single prompt (≈5x).
