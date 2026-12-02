"""Regression checks for PaperIngest on the real test-set PDFs (gitignored; skipped when absent)."""

from pathlib import Path

import pytest

from rqe.modes.paper.ingest import ingest

ROOT = Path(__file__).resolve().parents[1] / "eval" / "papers"
CASES = {
    "brockbank2026asking.pdf": ("Asking the right questions?", ["Abstract", "Introduction", "Results", "General Discussion"]),
    "teo2026assistants.pdf": ("AI Assistants Overassist", ["Abstract", "1 Introduction", "5 Results", "6 Discussion"]),
    "gkikas2611.34974.pdf": ("A Mental Health Monitoring", ["Abstract", "I. INTRODUCTION", "III. METHODOLOGY",
                                                            "A. Data Collection", "V. CONCLUSION"]),
}


@pytest.mark.parametrize("name", CASES)
def test_real_pdf_sections(name):
    pdf = ROOT / name
    if not pdf.exists():
        pytest.skip(f"{name} not present")
    p = ingest(pdf)
    title, must = CASES[name]
    titles = [s.title for s in p.sections]
    assert p.title.startswith(title)
    for t in must:
        assert t in titles, (t, titles)
    assert len(p.sections) <= 20                       # no body lines mistaken for headings
    assert not any("arXiv:" in t for t in titles)      # rotated sidebar ignored
    assert "REFERENCES" not in p.render().upper().split("[")[-1][:40]
    assert len(p.abstract) > 500
