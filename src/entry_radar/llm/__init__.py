"""LLM backends for the explainer, chosen by `LLM_PROVIDER` (default `ollama`).

    ollama     local model, no key (default)
    none       no generation: the API and app serve stored, re-verified answers or the deterministic brief
    anthropic  optional hosted backend, needs ANTHROPIC_API_KEY
    openai     optional hosted backend, needs OPENAI_API_KEY (OPENAI_BASE_URL works for compatible servers)
"""
from __future__ import annotations

import os
from collections.abc import Iterator

from entry_radar.llm.base import GenerationTimeout, LLMProvider, ProviderUnavailable
from entry_radar.llm.ollama import OllamaProvider


class NoProvider:
    """Generation switched off. Always unavailable, so callers fall back to verified text."""

    name = "none"
    model = "none"

    def available(self) -> tuple[bool, str]:
        return False, "LLM generation is switched off (LLM_PROVIDER=none)."

    def stream(self, system: str, user: str) -> Iterator[str]:
        raise ProviderUnavailable("LLM generation is switched off")
        yield ""  # pragma: no cover - makes this a generator


def get_provider(name: str | None = None) -> LLMProvider:
    name = (name or os.environ.get("LLM_PROVIDER", "ollama")).lower()
    if name == "ollama":
        return OllamaProvider()
    if name in ("none", "off", ""):
        return NoProvider()
    if name in ("anthropic", "openai"):
        from entry_radar.llm import hosted  # imported lazily: hosted backends are strictly opt-in

        return hosted.AnthropicProvider() if name == "anthropic" else hosted.OpenAIProvider()
    raise ValueError(f"Unknown LLM_PROVIDER {name!r}; use ollama, none, anthropic or openai")


__all__ = ["GenerationTimeout", "LLMProvider", "NoProvider", "OllamaProvider", "ProviderUnavailable", "get_provider"]
