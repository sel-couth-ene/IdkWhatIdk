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

## Phase 2: system vs baselines (run `phase2-20261202-174517`, 2026-12-02)

Same setup as Phase 1. Two conditions are new: B1 v2 (`b1`, the strengthened opponent) and a `full_paper` ceiling.
B0, B1 v1 and abstract_only were served from cache, so their numbers are identical to Phase 1.

| paper | abstract_only (floor) | full_paper (ceiling) | B0 | B1 v1 | **B1 v2** | **system** |
|---|---|---|---|---|---|---|
| **M1 understanding %** | | | | | | |
| brockbank2026 | 36.8 ± 3.8 | 51.5 ± 1.8 | 47.1 ± 3.5 | 48.2 ± 7.2 | **49.7 ± 4.1** | 45.9 ± 4.9 |
| teo2026 | 38.6 ± 5.8 | 63.5 ± 7.7 | **57.0 ± 6.7** | 46.0 ± 5.9 | 50.0 ± 7.0 | 45.4 ± 8.0 |
| gkikas_eeg | 46.3 ± 3.6 | 48.6 ± 6.7 | **48.0 ± 11.5** | 40.6 ± 5.5 | 43.4 ± 5.1 | 40.0 ± 4.4 |
| **M2 question-set coverage %** | | | | | | |
| brockbank2026 | | | 84.1 | 73.5 | 80.9 | 59.1 |
| teo2026 | | | 80.3 | 66.0 | 89.2 | 46.0 |
| gkikas_eeg | | | 72.0 | 60.9 | 79.1 | 56.0 |
| **M3 generic rate** (brock / teo / eeg) | | | .20 / .12 / .20 | 0 / 0 / 0 | 0 / 0 / 0 | .04 / 0 / .16 |
| **M4 leak rate** (brock / teo / eeg) | | | .96 / .88 / 1.00 | .47 / .08 / .46 | .24 / .00 / .16 | **.04 / .00 / .00** |
| **gen $ per paper** | 0 | 0 | ~0.033 | ~0.031 | ~0.030 | **~0.085** |
| **gen latency s** | 0 | 0 | ~11.5 | ~9.6 | ~7.4 | **~55** |

New spend for this run: $3.23. Total so far: about $6.65 of $50.

### Verdict, plainly
**The system does not beat the baselines on the primary metric.** It is below the best baseline on every paper:
−3.8 vs B1 v2 on Brockbank, −11.6 vs B0 on Teo, −8.0 vs B0 on EEG. It is also below B1 v2 on all three papers (by 3-5 points, about 1 sd).
Each gap alone is within noise at n = 5, but the direction is consistent, and the M2 gap is large (−22 to −43 points vs B1 v2).
It costs about 3x as much and is about 5-8x slower.

**Where it wins:** leakage. It is 0-4% against 0-24% for B1 v2 and 88-100% for B0. That's the leak gate doing what a
polite instruction doesn't. The one leak on Brockbank was coded "minor local correction".

### Why it loses (diagnosis from cached replays, $0)
- **The scorer is not the problem.** Planned coverage of the system's own claims was about 55-65%. M2 measured 46-59% on the eval claims.
- **The leak gate costs some coverage:** it struck 2-8 candidates per run, and planned gain fell 10-20% versus no gate.
- **The main cause is a weak candidate pool.** The generator writes about 1.3 claim-units per candidate, because the
  prompt shows each claim with its P(known) and asks for typed questions "aimed at" specific claims. B1 v2's
  questions carry about 3 claims each. Greedy selection can't select coverage that isn't in the pool.

### Other observations
- **B1 v2 beats B1 v1 everywhere** (M1 +1.5 / +4.0 / +2.8, M2 +7 to +23, leakage down). It beats B0 on Brockbank and
  loses to it on Teo and EEG.
- **The EEG paper doesn't discriminate under this metric.** Floor 46.3 and ceiling 48.6 are within noise of each other,
  because the abstract already contains most of the weighted claims. Treat EEG numbers as uninformative, not as a win or loss.
- **The ceiling is low** (49-64%) because the format is 5 sentences against 15 claims. B0 on Teo reaches 90% of the ceiling.
