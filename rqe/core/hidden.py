"""Hidden answer store. Answers go in; nothing user-facing ever reads from here except `reveal`.

Phase 2 only writes to it. Phase 3's orchestrator enforces the access rule (attempt first, then an
explicit `reveal`), and the withholding test checks that no answer text reaches user-facing output.
"""

from __future__ import annotations

import json
from pathlib import Path


class HiddenStore:
    def __init__(self, path: str | Path | None = None):
        self._answers: dict[str, dict] = {}
        self.path = Path(path).expanduser() if path else None

    def put(self, qid: str, answer: str, sections: list[str]) -> None:
        self._answers[qid] = {"answer": answer, "sections": sections}

    def _get(self, qid: str) -> dict:
        """Internal access for agents (checker, hint ladder). Never print this."""
        return self._answers[qid]

    def ids(self) -> list[str]:
        return list(self._answers)

    def save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self._answers))

    def __repr__(self) -> str:  # never leak answers through a debug print
        return f"HiddenStore({len(self._answers)} hidden answers)"
