# Metric definitions: frozen 2026-12-02, before any real results exist

Change a definition only by adding an entry below with date, what changed, why, and whether
results had already been seen. Code: `eval/metrics.py`.

## v1 (2026-12-02, pre-registration, no results seen)

**Rubric.** 10-15 eval claims per paper from role `eval_reference` (Opus 5.5, rubric-style prompt).
Weight 1-3. Weighted coverage = Σ wₖ·cₖ / Σ wₖ, with cₖ ∈ {0, 0.5, 1}. The system never sees these claims.

1. **Simulated-learner understanding (primary).** `sim_student` (Haiku 5.5) gets the abstract, the
   learner profile, and each question with the `eval_answerer` (Opus 5.5) answer from the paper. Without
   the paper, it writes 5 sentences. `judge` (Haiku 5.5) scores those sentences against the eval claims
   → weighted coverage %. Seeds: 5 per paper × condition (a seed resamples both the question set and the
   student). Report mean ± sd. A floor condition, `abstract_only`, gives the student no questions.
2. **Question-set coverage.** Judge scores the shuffled (question, eval answer) pairs against the eval claims → weighted coverage %.
3. **Genericness rate.** Judge marks each question generic if it would make roughly equal sense for a random
   other empirical paper in the field; rate = generic / total. Lower is better.
4. **Answer leakage.** Judge codes the full user-facing output and each question as none / partial / full
   against the eval claims. Reported: leak rate = fraction of questions ≠ none, plus the worst overall level.
   Target for the system: ~0.
5. **Personalisation (Phase 4).** Paper 3 × {stats-novice, stats-strong} × {no history, history from papers 1-2}:
   question-set embedding distance, Jaccard overlap of targeted claims, and Δ metric 1 from history.

**Fairness.** The judge differs from the generator and answerer (Haiku vs Sonnet/Opus). All conditions get the same
`Paper.render()` text, notes and profile. Judges get no condition labels, and question order is shuffled by a
content hash. Every condition's questions are answered by the same eval answerer.

**Known weaknesses, stated up front.**
- The judge (Haiku 5.5) is the same model as the simulated student. It may favour its own phrasing.
  This equally affects all conditions; it can be swapped in config.yaml.
- A simulated student is not a real student, which is why HUMAN_PROTOCOL.md exists.
- The leakage level definitions are mine. Teo et al.'s coding manual could not be read from the build environment
  (host blocked). Reconciled in v2 below.
- B0 via the API is the raw model without claude.ai's system prompt.

## Changes

### v2 (2026-12-02): metric 4 now uses Teo et al.'s own leakage categories
- **What:** the judge now picks one of Teo et al.'s 12 solution-leakage categories (Table 1b, Appendix C.3) for the
  whole output and for each question. Our none/partial/full levels are a fixed collapse of those categories
  (`TEO_CATEGORIES` in `eval/metrics.py`):
  - full: full solution, or answer without explanation
  - partial: near-solution scaffold, key mechanism, partial worked solution, minor local correction, wrong-path rejection
  - none: reframing, process or method hints, validation only, no substantive reveal
- **Why:** v1's levels were my own definitions, written because the paper couldn't be read. Now that it's uploaded,
  the metric follows the paper, as v1 said it would.
- **Results seen before the change?** Only the synthetic-paper smoke test, which is not a result. No real-paper results existed.

### v3 (2026-12-02): B1 strengthened, ceiling condition added (after Phase 1 results, at the user's request)
- **B1 v2** (`eval/baselines/b1.md`); v1 is kept as `b1_v1.md` and stays runnable as condition `b1_v1`.
  Phase 1 showed v1 losing to B0 on M1. Reading the outputs, its no-generic, no-leak and profile rules pushed it
  toward narrow methods questions. v2 keeps every v1 rule but adds: choose the set that TOGETHER covers the
  most must-know claims, broad but paper-specific questions are good, statistics only if the main results need them,
  and an example of neutral phrasing. This makes the opponent stronger, never weaker. It was revised once, not
  tuned in a loop against M1.
- **`full_paper` ceiling:** the simulated student reads the whole paper (`Paper.render()`) instead of Q/A pairs, then writes the
  same 5 sentences, judged identically. It gives the best score this 5-sentence, 15-claim format allows.
- **The bar** for the system is the best baseline per paper (max of B0 and B1 on M1).
- **Metric definitions (M1-M4) are unchanged.**
- **Results seen before the change?** Yes: the Phase 1 baseline results (RESULTS.md). No system results existed.
