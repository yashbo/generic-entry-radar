"""Provider interface for the explainer's text generator.

A provider only turns (system prompt, user prompt) into text. Everything that makes the explainer trustworthy
(the pre-computed brief, the fact check, the retry, the fallback) lives outside it, so any backend, local or
hosted, gets the same guardrails.
"""
from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol, runtime_checkable

MAX_TOKENS = 450  # the answer format asks for under 200 words (~300 tokens)
MAX_SECONDS = 90  # wall-clock cap per answer


class GenerationTimeout(RuntimeError):
    """Generation ran past MAX_SECONDS."""


class ProviderUnavailable(RuntimeError):
    """The provider cannot run (not installed, no key, server down)."""


@runtime_checkable
class LLMProvider(Protocol):
    name: str
    model: str

    def available(self) -> tuple[bool, str]:
        """(ok, human-readable status). Must be cheap and must never raise."""
        ...

    def stream(self, system: str, user: str) -> Iterator[str]:
        """Yield text pieces. Raises GenerationTimeout or RuntimeError on failure."""
        ...
