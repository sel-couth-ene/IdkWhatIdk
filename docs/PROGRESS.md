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

### Blocked (needs the user)
1. No `ANTHROPIC_API_KEY` in the environment.
2. Network policy blocks `cicl.stanford.edu`, `arxiv.org` and `escholarship.org`. The PDFs can't be fetched, and
   the held-out CogSci papers can't be chosen from here.
3. PaperIngest is tested only on a synthetic single-column PDF. CogSci papers are two-column; heading
   detection needs checking on the real PDFs (`rqe ingest <pdf>` prints the sections).

### Next (Phase 2, after ✋)
QuestionGenerator, Answerer, InfoGainScorer, greedy selection, then the `system` condition in `rqe eval`.
