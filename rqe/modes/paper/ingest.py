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


ROMAN_CAPS = re.compile(r"^[IVX]+\.\s+[A-Z][A-Z\s&:\-–]{3,60}$")      # IEEE: "III. METHODOLOGY"
LETTER_SUB = re.compile(r"^[A-H]\.\s+[A-Z][\w\s&:,\-–()]{2,70}$")       # IEEE: "A. Data Collection" (italic)


def _is_heading(text: str, size: float, bold: bool, body: float, italic: bool = False) -> bool:
    t = text.strip()
    if not t or len(t) > 90 or t.endswith((".", ",", ";")) and not NUMBERED.match(t):
        return False
    if ROMAN_CAPS.match(t) and size >= body * 0.98:
        return True
    if LETTER_SUB.match(t) and italic and len(t.split()) <= 10 and size >= body * 0.98:
        return True
    low = re.sub(r"^(\d+(\.\d+)*\.?|[IVX]+\.)\s+", "", t).lower().strip(": ")
    if low in KNOWN or re.match(r"^(experiment|study)\s+\d+", low):
        return size >= body * 0.98 or bold
    if NUMBERED.match(t) and (bold or size > body * 1.05):
        return True
    return size >= body * 1.18 and len(t.split()) <= 12


Line = tuple[int, str, float, bool, bool]  # page, text, size, bold, italic


def _lines_pymupdf(path: Path) -> list[Line]:
    import pymupdf

    out = []
    with pymupdf.open(path) as doc:
        for pno, page in enumerate(doc, start=1):
            for block in page.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    if abs(line["dir"][0] - 1) > 0.01:
                        continue  # rotated text, e.g. the arXiv sidebar stamp
                    spans = [s for s in line["spans"] if s["text"].strip()]
                    if not spans:
                        continue
                    # Join raw span text (spans carry their own spaces), so fake small caps
                    # ("I" + "NTRODUCTION" in a smaller size) come back as one word.
                    text = re.sub(r"\s+", " ", "".join(s["text"] for s in line["spans"])).strip()
                    size = max(s["size"] for s in spans)
                    bold = all(("bold" in s["font"].lower()) or ("medi" in s["font"].lower()) or (s["flags"] & 16)
                               for s in spans)
                    italic = all(("ital" in s["font"].lower()) or (s["flags"] & 2) for s in spans)
                    out.append((pno, text, size, bold, italic))
    return out


def _lines_pdfplumber(path: Path) -> list[Line]:
    import pdfplumber

    out = []
    with pdfplumber.open(path) as pdf:
        for pno, page in enumerate(pdf.pages, start=1):
            for line in page.extract_text_lines() or []:
                chars = line.get("chars") or []
                size = max((c.get("size", 10) for c in chars), default=10)
                fonts = [(c.get("fontname") or "").lower() for c in chars]
                bold = bool(fonts) and all("bold" in f for f in fonts)
                italic = bool(fonts) and all("ital" in f for f in fonts)
                out.append((pno, line["text"], size, bold, italic))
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
        if sum(len(ln[1]) for ln in lines) < 500:
            raise ValueError("too little text")
    except Exception:
        extractor = "pdfplumber"
        lines = _lines_pdfplumber(path)
    if not lines:
        raise ValueError(f"no text extracted from {path}")

    # Body size = the size carrying the most characters (half-point bins). A plain median is
    # dragged down by small table, caption and reference text in two-column papers.
    weight: dict[float, int] = {}
    for ln in lines:
        b = round(ln[2] * 2) / 2
        weight[b] = weight.get(b, 0) + len(ln[1])
    body = max(weight, key=weight.get)
    title_size = max(ln[2] for ln in lines if ln[0] == 1)
    title = " ".join(ln[1] for ln in lines if ln[0] == 1 and ln[2] == title_size)[:300]

    # Merge a bare section number on its own line with the heading text after it ("1" / "Introduction").
    merged: list = []
    for ln in lines:
        if merged and re.fullmatch(r"\d+(\.\d+)*\.?", merged[-1][1]) and merged[-1][2] > body * 1.05 \
                and ln[0] == merged[-1][0]:
            p, t, sz, b, it = merged.pop()
            ln = (p, f"{t} {ln[1]}", max(sz, ln[2]), b and ln[3], it and ln[4])
        merged.append(ln)
    lines = merged

    sections: list[dict] = []
    cur = {"title": "Front matter", "page_start": 1, "lines": []}
    for pno, text, size, bold, italic in lines:
        if pno == 1 and size == title_size and not sections and not cur["lines"]:
            continue  # the title itself
        m = re.match(r"^Abstract\s*[—–:.-]\s*(.+)", text)
        if m:  # IEEE-style inline abstract: "Abstract—Mental health ..."
            sections.append({**cur, "page_end": cur.get("page_end", cur["page_start"])})
            cur = {"title": "Abstract", "page_start": pno, "lines": [m.group(1)], "page_end": pno}
            continue
        if _is_heading(text, size, bold, body, italic):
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
