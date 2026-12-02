"""Provider interface. Every specialist agent talks to an LLM only through this.

Swapping a specialist to another provider/model is a config.yaml change:
`roles.<role>.provider` + `roles.<role>.model`. Nothing else imports a vendor SDK.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

Message = dict  # {"role": "user"|"assistant", "content": str | list[block]}


@dataclass
class Usage:
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0


@dataclass
class CallRecord:
    role: str
    tags: dict
    usage: Usage
    cached: bool


@dataclass
class Ledger:
    """Every LLM call lands here, so every eval condition can report tokens, $ and latency."""
    records: list[CallRecord] = field(default_factory=list)

    def add(self, rec: CallRecord) -> None:
        self.records.append(rec)

    def summary(self, **match) -> dict:
        rows = [r for r in self.records if all(r.tags.get(k) == v for k, v in match.items())]
        tot = {"calls": len(rows), "cached_calls": sum(r.cached for r in rows),
               "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "latency_s": 0.0}
        for r in rows:
            # Cached calls report what they cost when first made, so a rerun's
            # numbers equal a cold run's. `cached_calls` shows how many were free this time.
            tot["input_tokens"] += r.usage.input_tokens + r.usage.cache_read_tokens + r.usage.cache_write_tokens
            tot["output_tokens"] += r.usage.output_tokens
            tot["cost_usd"] += r.usage.cost_usd
            tot["latency_s"] += r.usage.latency_s
        tot["cost_usd"] = round(tot["cost_usd"], 5)
        tot["latency_s"] = round(tot["latency_s"], 2)
        return tot

    def dump(self) -> list[dict]:
        return [{"role": r.role, "tags": r.tags, "cached": r.cached, **asdict(r.usage)} for r in self.records]


LEDGER = Ledger()


@runtime_checkable
class LLMClient(Protocol):
    model: str

    def complete(self, messages: list[Message], schema: type[T], *, system: str | None = None,
                 seed: int = 0) -> tuple[T, Usage]:
        """Structured call. Returns a validated pydantic instance."""

    def complete_text(self, messages: list[Message], *, system: str | None = None,
                      seed: int = 0) -> tuple[str, Usage]:
        """Plain-text call. Used only where the *baseline itself* is plain chat (B0/B1),
        so we measure what a student actually sees from one message."""


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.s = time.perf_counter() - self.t0
