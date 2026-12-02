# Results

Real numbers only. Metric definitions: `METRICS_CHANGELOG.md` (v2). Raw outputs are in `eval/runs/` (gitignored).

## Phase 1: baselines (run `phase1-20261202-172136`, 2026-12-02)

Profile `default`, no notes, 5 seeds per paper × condition, mean ± sd.
Models: generator Sonnet 5.5 · eval claims and eval answerer Opus 5.5 · student and judge Haiku 5.5.

| paper | condition | understanding % (M1, primary) | question-set coverage % (M2) | generic rate (M3) | leak rate (M4) | gen $ / paper | gen latency s |
|---|---|---|---|---|---|---|---|
| brockbank2026 | abstract_only | 36.8 ± 3.8 | — | — | — | 0 | 0 |
| brockbank2026 | B0 | 47.1 ± 3.5 | 84.1 ± 2.6 | 0.20 | 0.96 | 0.030 | 11.3 |
| brockbank2026 | B1 | 48.2 ± 7.2 | 73.5 ± 6.6 | 0.00 | 0.47 | 0.028 | 9.9 |
| teo2026 | abstract_only | 38.6 ± 5.8 | — | — | — | 0 | 0 |
| teo2026 | B0 | **57.0 ± 6.7** | 80.3 ± 5.2 | 0.12 | 0.88 | 0.035 | 11.5 |
| teo2026 | B1 | 46.0 ± 5.9 | 66.0 ± 4.1 | 0.00 | 0.08 | 0.031 | 9.1 |
| gkikas_eeg (out of domain) | abstract_only | 46.3 ± 3.6 | — | — | — | 0 | 0 |
| gkikas_eeg | B0 | 48.0 ± 11.5 | 72.0 ± 5.0 | 0.20 | 1.00 | 0.035 | 11.9 |
| gkikas_eeg | B1 | 40.6 ± 5.5 | 60.9 ± 1.6 | 0.00 | 0.46 | 0.033 | 9.7 |

Eval overhead (claims, answers, judging, all conditions): $0.63 / $0.74 / $0.89 per paper. Whole run: **$3.42**, 402 calls.

### What this says, plainly
1. **Questions help, but not much, and not always.** On the two CogSci papers both baselines beat abstract-only by
   about 10-18 points. On the EEG paper, B0 is within noise of abstract-only, and B1 is *below* it (40.6 vs 46.3).
   The EEG abstract already lists the headline numbers, so the floor is high.
2. **B1 does not beat B0 on the primary metric.** It ties on Brockbank, loses on Teo (−11 points, about 1.7 sd),
   and loses on EEG. My "strong prompt" is weaker than the plain one where it counts.
   - Why, from reading the outputs: B0 asks broad, paper-specific questions ("Does conversation help at all, relative
     to guessing a typical person's responses?"). Their answers are mini-summaries of key results, so M2 coverage is
     high (72-84%).
   - B1's no-generic, no-leak and profile-targeting rules push it toward narrow method questions (random
     intercepts, Δelpd), whose answers cover fewer claims (61-74%).
3. **Leakage: polite instructions don't stop it (Teo replicated).** B0 leaks on 88-100% of questions, because it
   writes the answers right under them. B1 is explicitly told not to state, hint or presuppose results, and still
   leaks on 8-47% of questions, mostly "answer revealed without full explanation" through presuppositions in the question stem.
4. **Genericness:** B0 12-20%, B1 0%.

### Consequences for the system (decided before Phase 2 code)
- The bar is the **best baseline per paper** (max of B0 and B1 on M1), not B1 alone. That's B0 on Teo and EEG.
- Leakage is where single prompts clearly fail. D3 has to be enforced in code.

### Caveats
- n = 3 papers, 5 seeds. B0 vs B1 on Brockbank and EEG is within noise.
- The judge and the student are the same model (Haiku 5.5).
- M1 scores 5 sentences against 15 claims, so the achievable maximum is well under 100%. There is no ceiling condition yet.
