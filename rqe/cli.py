"""`rqe` command-line interface."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer

from .config import Clients, load_config
from .modes.paper.ingest import ingest as ingest_pdf
from .modes.paper.reference import extract_claims

app = typer.Typer(help="Right Question Engine: gives you the questions, not the answers.", no_args_is_help=True)


@app.command()
def ingest(pdf: Path, out: Optional[Path] = None):
    """Split a PDF into sections (debug view of exactly what every agent sees)."""
    paper = ingest_pdf(pdf)
    typer.echo(f"{paper.title}\nextractor={paper.extractor} sections={len(paper.sections)}\n")
    for s in paper.sections:
        typer.echo(f"  {s.id:>4}  p.{s.page_start}-{s.page_end}  {s.title[:70]}  ({len(s.text)} chars)")
    if out:
        out.write_text(paper.render())


@app.command()
def claims(pdf: Path, eval_side: bool = typer.Option(False, "--eval", help="extract the eval-side rubric instead")):
    """Extract the hidden key claims (developer/eval use: students should not run this before reading)."""
    paper = ingest_pdf(pdf)
    role = "eval_reference" if eval_side else "reference_model"
    cs = extract_claims(paper, Clients(load_config()).get(role))
    typer.echo(json.dumps(cs.model_dump(), indent=2))


@app.command("eval")
def eval_cmd(papers: Optional[str] = typer.Option(None, help="comma-separated paper ids from eval/papers.yaml"),
             conditions: str = typer.Option("abstract_only,full_paper,b0,b1,system"),
             seeds: Optional[int] = None, profile: str = "default",
             final: bool = typer.Option(False, help="allow held-out papers (logged)")):
    """Run the evaluation harness (metrics 1-4) and write eval/runs/<timestamp>/."""
    from eval.run_eval import run

    res = run(papers.split(",") if papers else None, tuple(conditions.split(",")), seeds, profile, final=final)
    typer.echo((Path(res["run_dir"]) / "summary.md").read_text())
    typer.echo(f"\nfull results: {res['run_dir']}")


@app.command()
def read(pdf: Path, notes: Optional[Path] = None):
    """Interactive reading session (Phase 3)."""
    typer.echo("`rqe read` arrives in Phase 3 (orchestrator + withholding). Phase 1 ships the measuring stick only.")
    raise typer.Exit(1)


if __name__ == "__main__":
    app()
