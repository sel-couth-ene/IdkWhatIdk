# Human protocol (n = 1, me)

The simulated learner is a proxy. This is the real test: do *I* understand papers better with
the system than with the best single prompt (B1)?

## Design
- **Papers:** new papers I haven't read, roughly matched in length and field (CogSci proceedings or
  course readings). I can't reread a paper, so each paper gets exactly one condition.
- **Conditions alternate:** system, B1, system, B1, ... The first condition is decided by a coin flip
  and logged before the first paper. Target: ≥ 8 papers (4 per condition) before drawing any conclusion.
- **Same time budget:** 45 minutes of reading per paper in both conditions, timer on.
  - **System:** `rqe read paper.pdf`. Answer its questions, use hints and `reveal` as needed.
  - **B1:** paste the B1 prompt (`eval/baselines/b1.md`) into Claude with the paper, then answer
    the questions myself the same way. In this condition I can look things up in the paper but not ask Claude for answers.
- **Test, 24 h later (± 2 h):** without the paper or notes, write a 5-sentence explanation of the paper.
  `rqe test <paper_id>` (Phase 4) records it and grades it against the eval claims with the same judge as metric 1.
- **Also logged:** my own questions written before seeing any generated ones (D4), self-rated understanding
  1-7 right after reading and again at the 24 h test, and the time actually spent.

## Logging
Everything goes in the same SQLite DB as the learner model (`~/.rqe/learner.db`, table `human_trials`):
paper_id, condition, start/end time, my questions, attempts, hints used, reveals, the 24 h explanation,
its coverage score, and self-ratings.

## Confounds (honest list)
- **Paper difficulty varies** more than the condition effect probably does. Mitigation: alternate conditions,
  and report per-paper scores, not just means. With n ≈ 8 this can't be fully controlled.
- **Learning to read papers:** I'll get better at reading papers over the weeks regardless of condition.
  Alternation spreads this across conditions but doesn't remove it.
- **Not blind:** I know which condition I'm in, and I built the system. Expect a motivation/expectancy bias
  toward the system. The 24 h test is graded by the LLM judge, not by me, so at least scoring is blind.
- **Prior knowledge:** some papers will be closer to what I know. Rate familiarity 1-5 before reading.
- **The judge's rubric** comes from the same eval-claims extraction as the automated eval. If it is wrong,
  both conditions are scored against a wrong key.
- **n = 1:** this tells me about me. It is a sanity check on the simulated metric, not a general result.

## Analysis (decided now, before data)
Primary: mean 24 h coverage, system vs B1, with per-paper points shown. Secondary: self-rated understanding vs
actual coverage (am I calibrated?), and whether my own pre-questions' coverage rises over time (D4: needing the tool less).
