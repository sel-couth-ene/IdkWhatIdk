"""Load config.yaml and build one cached LLMClient per agent role."""

from __future__ import annotations

from pathlib import Path

import yaml

from .providers.base import LLMClient
from .providers.cache import CachedClient

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path | None = None) -> dict:
    return yaml.safe_load(Path(path or ROOT / "config.yaml").read_text())


def _make_provider(name: str, settings: dict, pricing: dict) -> LLMClient:
    if name == "anthropic":
        from .providers.anthropic_client import AnthropicClient
        return AnthropicClient(settings["model"], max_tokens=settings["max_tokens"],
                               effort=settings.get("effort"), fallbacks=settings.get("fallbacks"),
                               pricing=pricing)
    # Add other providers here (openai, local, ...). Each just has to satisfy LLMClient.
    raise ValueError(f"unknown provider {name!r}")


class Clients:
    """`clients.get("judge")` -> a CachedClient for that role."""

    def __init__(self, cfg: dict, override: LLMClient | dict[str, LLMClient] | None = None):
        self.cfg, self.override, self._cache = cfg, override, {}

    def settings(self, role: str) -> dict:
        return {**self.cfg["defaults"], **self.cfg["roles"][role]}

    def get(self, role: str) -> CachedClient:
        if role not in self._cache:
            s = self.settings(role)
            if isinstance(self.override, dict):
                inner = self.override.get(role) or self.override["*"]
            elif self.override is not None:
                inner = self.override
            else:
                inner = _make_provider(s["provider"], s, self.cfg.get("pricing", {}))
            self._cache[role] = CachedClient(inner, self.cfg["paths"]["cache_dir"], role,
                                             settings={k: s.get(k) for k in ("model", "effort", "max_tokens")})
        return self._cache[role]
