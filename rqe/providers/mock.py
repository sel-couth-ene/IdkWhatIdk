"""Deterministic offline LLMClient for tests and `--mock` dry runs.

Handlers are keyed by the schema class name (structured calls) or by "text" (plain calls).
Each handler gets (messages, system, seed) and returns the output. The same inputs always
give the same output, so the pipeline-determinism test has something to hold on to.
"""

from __future__ import annotations

import hashlib
from typing import Callable

from .base import Message, T, Usage

Handler = Callable[[list[Message], str | None, int], object]


def stable_int(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


class MockLLM:
    def __init__(self, handlers: dict[str, Handler], model: str = "mock-model"):
        self.handlers, self.model = handlers, model
        self.calls: list[dict] = []  # every prompt, so tests can inspect what was sent

    def _usage(self, messages, system) -> Usage:
        n = sum(len(str(m["content"])) for m in messages) + len(system or "")
        return Usage(model=self.model, input_tokens=n // 4, output_tokens=50, cost_usd=0.0, latency_s=0.0)

    def complete(self, messages: list[Message], schema: type[T], *, system: str | None = None,
                 seed: int = 0) -> tuple[T, Usage]:
        self.calls.append({"schema": schema.__name__, "messages": messages, "system": system, "seed": seed})
        h = self.handlers.get(schema.__name__)
        if h is None:
            raise KeyError(f"MockLLM has no handler for schema {schema.__name__}")
        out = h(messages, system, seed)
        return (out if isinstance(out, schema) else schema.model_validate(out)), self._usage(messages, system)

    def complete_text(self, messages: list[Message], *, system: str | None = None,
                      seed: int = 0) -> tuple[str, Usage]:
        self.calls.append({"schema": "text", "messages": messages, "system": system, "seed": seed})
        return str(self.handlers["text"](messages, system, seed)), self._usage(messages, system)
