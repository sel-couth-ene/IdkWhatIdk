"""PaperIngest: PDF -> sections with ids and page numbers.

PyMuPDF first (it gives font sizes, which we use to find headings). pdfplumber is the fallback
when PyMuPDF fails or pulls out almost no text.

Single-prompt check: a model handed the PDF directly could also split it into sections.
We do it in code so every condition (baselines and system) gets byte-identical text with the
same section ids, which the fairness controls require.
"""

from __future__ import annotations

import re
import statistics
from pathlib import Path

from pydantic import BaseModel

NUMBERED = re.compile(r"^(\d+(\.\d+)*\.?|[IVX]+\.)\s+[A-Z][\w\s:,'’\-–?()&/]{1,80}$")
KNOWN = {"abstract", "introduction", "background", "related work", "method", "methods", "results",
         "discussion", "general discussion", "conclusion", "conclusions", "limitations",
         "references", "acknowledgments", "acknowledgements", "appendix", "experiment", "study",
         "materials", "procedure", "participants", "design", "analysis", "experiments"}
DROP = {"references", "acknowledgments", "acknowledgements", "bibliography"}


class Section(BaseModel):
    id: str
    title: str
    page_start: int
    page_end: int
    text: str


class Paper(BaseModel):
    paper_id: str
    title: str
    abstract: str
    sections: list[Section]
    extractor: str

    def section(self, sid: str) -> Section | None:
        return next((s for s in self.sections if s.id == sid), None)

    def render(self) -> str:
        """The exact paper text every agent and every baseline receives."""
        parts = [f"TITLE: {self.title}"]
        for s in self.sections:
            pages = f"p.{s.page_start}" if s.page_start == s.page_end else f"p.{s.page_start}-{s.page_end}"
            parts.append(f"\n[{s.id} · {s.title} · {pages}]\n{s.text.strip()}")
        return "\n".join(parts)


def _is_heading(text: str, size: float, bold: bool, body: float) -> bool:
    t = text.strip()
    if not t or len(t) > 90 or t.endswith((".", ",", ";")) and not NUMBERED.match(t):
        return False
    low = re.sub(r"^(\d+(\.\d+)*\.?|[IVX]+\.)\s+", "", t).lower().strip(": ")
    if low in KNOWN or re.match(r"^(experiment|study)\s+\d+", low):
        return size >= body * 0.98 or bold
    if NUMBERED.match(t) and (bold or size > body * 1.05):
        return True
    return size >= body * 1.18 and len(t.split()) <= 12


def _lines_pymupdf(path: Path) -> list[tuple[int, str, float, bool]]:
    import pymupdf

    out = []
    with pymupdf.open(path) as doc:
        for pno, page in enumerate(doc, start=1):
            for block in page.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    spans = [s for s in line["spans"] if s["text"].strip()]
                    if not spans:
                        continue
                    text = " ".join(s["text"].strip() for s in spans)
                    size = max(s["size"] for s in spans)
                    bold = all(("bold" in s["font"].lower()) or (s["flags"] & 16) for s in spans)
                    out.append((pno, text, size, bold))
    return out


def _lines_pdfplumber(path: Path) -> list[tuple[int, str, float, bool]]:
    import pdfplumber

    out = []
    with pdfplumber.open(path) as pdf:
        for pno, page in enumerate(pdf.pages, start=1):
            for line in page.extract_text_lines() or []:
                chars = line.get("chars") or []
                size = max((c.get("size", 10) for c in chars), default=10)
                bold = bool(chars) and all("bold" in (c.get("fontname") or "").lower() for c in chars)
                out.append((pno, line["text"], size, bold))
    return out


def _dehyphen(lines: list[str]) -> str:
    txt = ""
    for ln in lines:
        if txt.endswith("-") and ln[:1].islower():
            txt = txt[:-1] + ln
        else:
            txt = f"{txt} {ln}" if txt else ln
    return re.sub(r"\s+", " ", txt).strip()


def ingest(path: str | Path, paper_id: str | None = None) -> Paper:
    path = Path(path)
    extractor = "pymupdf"
    try:
        lines = _lines_pymupdf(path)
        if sum(len(t) for _, t, _, _ in lines) < 500:
            raise ValueError("too little text")
    except Exception:
        extractor = "pdfplumber"
        lines = _lines_pdfplumber(path)
    if not lines:
        raise ValueError(f"no text extracted from {path}")

    body = statistics.median(s for _, _, s, _ in lines)
    title_size = max(s for p, _, s, _ in lines if p == 1)
    title = " ".join(t for p, t, s, _ in lines if p == 1 and s == title_size)[:300]

    sections: list[dict] = []
    cur = {"title": "Front matter", "page_start": 1, "lines": []}
    for pno, text, size, bold in lines:
        if pno == 1 and size == title_size and not sections and not cur["lines"]:
            continue  # the title itself
        if _is_heading(text, size, bold, body):
            if cur["lines"] or sections:
                sections.append({**cur, "page_end": cur.get("page_end", cur["page_start"])})
            cur = {"title": text.strip(), "page_start": pno, "lines": []}
            continue
        cur["lines"].append(text)
        cur["page_end"] = pno
    sections.append({**cur, "page_end": cur.get("page_end", cur["page_start"])})

    abstract = ""
    kept: list[Section] = []
    for s in sections:
        name = re.sub(r"^(\d+(\.\d+)*\.?|[IVX]+\.)\s+", "", s["title"]).lower().strip(": ")
        if name in DROP:
            break  # the reference list is not paper content; also stop before the appendices that follow it
        text = _dehyphen(s["lines"])
        if not text:
            continue
        if name == "abstract":
            abstract = text
        kept.append(Section(id=f"S{len(kept) + 1}", title=s["title"], page_start=s["page_start"],
                            page_end=s["page_end"], text=text))
    if not abstract:
        # No "Abstract" heading (common in CogSci templates): take the first paragraph-sized chunk.
        first = next((s for s in kept if len(s.text) > 400), kept[0])
        abstract = first.text[:1800]
    return Paper(paper_id=paper_id or path.stem, title=title, abstract=abstract, sections=kept,
                 extractor=extractor)
