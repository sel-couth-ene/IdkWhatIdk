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
  (host blocked). They must be reconciled with the paper before Phase 3 results; log the change here.
- B0 via the API is the raw model without claude.ai's system prompt.

## Changes
(none yet)
