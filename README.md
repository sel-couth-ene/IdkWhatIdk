# IdkWhatIdk: Right Question Engine
I don't know what I don't know.

`rqe` gives you the 3-5 questions you most need to answer to understand a research paper, and **withholds the answers** until you've tried. Mode 1 of a larger "right question engine".

It has to beat one message to Claude. See [CLAUDE.md](CLAUDE.md) for the four differentiators (D1-D4) and the evaluation rules.

```bash
pip install -e ".[dev]"
python -m pytest -q                      # offline, mocked LLM
export ANTHROPIC_API_KEY=...             # needed for real runs
# put PDFs where eval/papers.yaml says, then:
rqe ingest eval/papers/brockbank2026asking.pdf
rqe eval --papers brockbank2026,teo2026,gkikas_eeg --conditions abstract_only,b0,b1
```

Status: Phase 1 (measuring stick). See [docs/PROGRESS.md](docs/PROGRESS.md) and [eval/RESULTS.md](eval/RESULTS.md).

The earlier LangGraph design prototype lives in `idkwhatidk/` and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
