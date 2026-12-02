"""Anthropic implementation of LLMClient."""

from __future__ import annotations

from .base import Message, T, Timer, Usage


class RefusalError(RuntimeError):
    pass


class AnthropicClient:
    def __init__(self, model: str, *, max_tokens: int = 16000, effort: str | None = None,
                 fallbacks: str | None = None, pricing: dict | None = None):
        import anthropic  # imported lazily so the tests and the mock path need no SDK or key

        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        self.model, self.max_tokens, self.effort = model, max_tokens, effort
        # Server-side refusal fallback ("default" routes by refusal category).
        # Not offered for Haiku; config sets it to null there.
        self.fallbacks = fallbacks
        self.pricing = pricing or {}

    # -- helpers ---------------------------------------------------------
    def _kwargs(self, system: str | None) -> dict:
        kw: dict = {"model": self.model, "max_tokens": self.max_tokens}
        if system:
            # The system prompt carries the paper text: cache it, because the same
            # paper goes to many calls (candidates, answers, judges).
            kw["system"] = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
        if self.effort:
            kw["output_config"] = {"effort": self.effort}
        if self.fallbacks:
            kw["betas"] = ["server-side-fallback-2026-07-01"]
            kw["fallbacks"] = self.fallbacks
        return kw

    def _usage(self, resp, seconds: float) -> Usage:
        u = resp.usage
        inp, out = u.input_tokens or 0, u.output_tokens or 0
        cr = getattr(u, "cache_read_input_tokens", 0) or 0
        cw = getattr(u, "cache_creation_input_tokens", 0) or 0
        p = self.pricing.get(getattr(resp, "model", self.model), self.pricing.get(self.model, {}))
        cost = (inp * p.get("input", 0) + out * p.get("output", 0) + cr * p.get("cache_read", 0)
                + cw * p.get("cache_write", 0)) / 1e6
        return Usage(model=getattr(resp, "model", self.model), input_tokens=inp, output_tokens=out,
                     cache_read_tokens=cr, cache_write_tokens=cw, cost_usd=cost, latency_s=seconds)

    @staticmethod
    def _check(resp) -> None:
        if resp.stop_reason == "refusal":
            det = getattr(resp, "stop_details", None)
            raise RefusalError(f"model refused: {getattr(det, 'category', None)}")
        if resp.stop_reason == "max_tokens":
            raise RuntimeError("hit max_tokens; raise roles.<role>.max_tokens in config.yaml")

    # -- LLMClient -------------------------------------------------------
    def complete(self, messages: list[Message], schema: type[T], *, system: str | None = None,
                 seed: int = 0) -> tuple[T, Usage]:
        with Timer() as t:
            with self.client.beta.messages.stream(messages=messages, output_format=schema,
                                                  **self._kwargs(system)) as stream:
                resp = stream.get_final_message()
        self._check(resp)
        parsed = getattr(resp, "parsed_output", None)
        if parsed is None:
            text = "".join(b.text for b in resp.content if b.type == "text")
            parsed = schema.model_validate_json(text)
        return parsed, self._usage(resp, t.s)

    def complete_text(self, messages: list[Message], *, system: str | None = None,
                      seed: int = 0) -> tuple[str, Usage]:
        with Timer() as t:
            with self.client.beta.messages.stream(messages=messages, **self._kwargs(system)) as stream:
                resp = stream.get_final_message()
        self._check(resp)
        return "".join(b.text for b in resp.content if b.type == "text"), self._usage(resp, t.s)
