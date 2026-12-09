"""Optional hosted backends (Anthropic, OpenAI). Off by default and never needed: nothing imports this
unless `LLM_PROVIDER=anthropic|openai` is set, and CI never sets it.

They talk to the plain HTTPS APIs with `requests`, so no extra SDK is required. The key comes only from the
environment (`ANTHROPIC_API_KEY` / `OPENAI_API_KEY`), is never logged and is never read at import time.
Replies are not streamed: the whole text is fact-checked before anything is shown anyway.
"""
from __future__ import annotations

import os
from collections.abc import Iterator

import requests

from entry_radar.llm.base import MAX_SECONDS, MAX_TOKENS, ProviderUnavailable


class _Hosted:
    name = ""
    key_env = ""
    model_env = ""
    default_model = ""

    def __init__(self, model: str | None = None) -> None:
        self.model = model or os.environ.get(self.model_env, self.default_model)

    def _key(self) -> str | None:
        return os.environ.get(self.key_env) or None

    def available(self) -> tuple[bool, str]:
        if not self._key():
            return False, f"Set {self.key_env} to use the {self.name} backend."
        return True, f"Using {self.name} {self.model}"

    def stream(self, system: str, user: str) -> Iterator[str]:
        key = self._key()
        if not key:
            raise ProviderUnavailable(f"{self.key_env} is not set")
        yield self._complete(key, system, user)

    def _complete(self, key: str, system: str, user: str) -> str:
        raise NotImplementedError


class AnthropicProvider(_Hosted):
    name = "anthropic"
    key_env = "ANTHROPIC_API_KEY"
    model_env = "ANTHROPIC_MODEL"
    default_model = "claude-sonnet-5-5"

    def _complete(self, key: str, system: str, user: str) -> str:
        r = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
            json={"model": self.model, "max_tokens": MAX_TOKENS, "temperature": 0.1, "system": system,
                  "messages": [{"role": "user", "content": user}]},
            timeout=MAX_SECONDS,
        )
        r.raise_for_status()
        return "".join(b.get("text", "") for b in r.json().get("content", []) if b.get("type") == "text")


class OpenAIProvider(_Hosted):
    name = "openai"
    key_env = "OPENAI_API_KEY"
    model_env = "OPENAI_MODEL"
    default_model = "gpt-4o-mini"

    def _complete(self, key: str, system: str, user: str) -> str:
        base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        r = requests.post(
            f"{base}/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": self.model, "max_tokens": MAX_TOKENS, "temperature": 0.1,
                  "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
            timeout=MAX_SECONDS,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"] or ""
