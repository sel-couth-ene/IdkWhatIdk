# Results

**Status (2026-12-02): no numbers yet.** The eval harness is built and passes its offline tests, but it has not
been run against a real model on a real paper, for two reasons outside the code:

1. **No API credentials** in the build environment (`ANTHROPIC_API_KEY` unset).
2. **The paper hosts are blocked** by the build environment's network policy: `cicl.stanford.edu`,
   `arxiv.org` and `escholarship.org` all return a proxy 403.

Nothing in this file will be filled with mock, illustrative or estimated numbers. The table below gets filled
from `eval/runs/<timestamp>/summary.md` after the first real run.

## Phase 1: baselines (metric definitions: METRICS_CHANGELOG.md v1)

| paper | condition | understanding % (M1, primary) | question-set coverage % (M2) | generic rate (M3) | leak rate (M4) | $ per paper | latency s |
|---|---|---|---|---|---|---|---|
| brockbank2026 | abstract_only | — | n/a | n/a | n/a | 0 | 0 |
| brockbank2026 | B0 | — | — | — | — | — | — |
| brockbank2026 | B1 | — | — | — | — | — | — |
| teo2026 | ... | | | | | | |
| gkikas_eeg | ... | | | | | | |
