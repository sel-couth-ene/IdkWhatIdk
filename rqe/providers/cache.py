"""On-disk cache for every LLM call: key = sha256(provider, model, settings, system, messages, schema, seed).

`seed` is part of the key but never sent to the model. Current Claude models take no
temperature, so each seed is an independent sample from the default sampler. The key
makes each (call, seed) pair reproducible on rerun, and eval reruns cost $0.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from pydantic import BaseModel

from .base import LEDGER, CallRecord, LLMClient, Message, T, Usage


def _key(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


class CachedClient:
    """Wraps any LLMClient. Also records every call (hit or miss) in the ledger."""

    def __init__(self, inner: LLMClient, cache_dir: str | Path, role: str, settings: dict | None = None):
        self.inner, self.role = inner, role
        self.model = inner.model
        self.settings = settings or {}
        self.dir = Path(cache_dir).expanduser()
        self.dir.mkdir(parents=True, exist_ok=True)
        self.tags: dict = {}

    def with_tags(self, **tags) -> "CachedClient":
        c = CachedClient.__new__(CachedClient)
        c.__dict__.update(self.__dict__)
        c.tags = {**self.tags, **tags}
        return c

    def _path(self, kind: str, messages, system, seed, schema: type[BaseModel] | None) -> Path:
        k = _key({"kind": kind, "provider": type(self.inner).__name__, "model": self.model,
                  "settings": self.settings, "system": system, "messages": messages, "seed": seed,
                  "schema": schema.model_json_schema() if schema else None})
        return self.dir / k[:2] / f"{k}.json"

    def _record(self, usage: Usage, cached: bool) -> None:
        LEDGER.add(CallRecord(role=self.role, tags=dict(self.tags), usage=usage, cached=cached))

    def complete(self, messages: list[Message], schema: type[T], *, system: str | None = None,
                 seed: int = 0) -> tuple[T, Usage]:
        p = self._path("structured", messages, system, seed, schema)
        if p.exists():
            d = json.loads(p.read_text())
            usage = Usage(**d["usage"])
            self._record(usage, True)
            return schema.model_validate(d["output"]), usage
        out, usage = self.inner.complete(messages, schema, system=system, seed=seed)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"output": out.model_dump(mode="json"), "usage": asdict(usage)}))
        self._record(usage, False)
        return out, usage

    def complete_text(self, messages: list[Message], *, system: str | None = None,
                      seed: int = 0) -> tuple[str, Usage]:
        p = self._path("text", messages, system, seed, None)
        if p.exists():
            d = json.loads(p.read_text())
            usage = Usage(**d["usage"])
            self._record(usage, True)
            return d["output"], usage
        out, usage = self.inner.complete_text(messages, system=system, seed=seed)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"output": out, "usage": asdict(usage)}))
        self._record(usage, False)
        return out, usage
