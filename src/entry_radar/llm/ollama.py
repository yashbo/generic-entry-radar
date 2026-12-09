"""Local Ollama backend. No key, no network beyond localhost."""
from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator

import requests

from entry_radar.llm.base import MAX_SECONDS, MAX_TOKENS, GenerationTimeout


class OllamaProvider:
    name = "ollama"

    def __init__(self, host: str | None = None, model: str | None = None, num_ctx: int | None = None) -> None:
        self.host = (host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        # llama3.2:3b fits a 4 GB GPU; use llama3.1:8b with more memory
        self.model = model or os.environ.get("OLLAMA_MODEL", "llama3.2:3b")
        # briefs are short; a larger context spills off a small GPU
        self.num_ctx = num_ctx or int(os.environ.get("OLLAMA_NUM_CTX", "4096"))

    def available(self) -> tuple[bool, str]:
        try:
            r = requests.get(f"{self.host}/api/tags", timeout=3)
            r.raise_for_status()
        except requests.RequestException:
            return False, f"Ollama is not running at {self.host}. Install it from ollama.com, then run `ollama serve`."
        names = {m.get("name", "") for m in r.json().get("models", [])}
        if self.model not in names and f"{self.model}:latest" not in names:
            return False, f"Model `{self.model}` is not pulled. Run `ollama pull {self.model}` (or set OLLAMA_MODEL)."
        return True, f"Using {self.model}"

    def _post(self, system: str, user: str) -> requests.Response:
        # Hard limits: without num_predict a small model can loop and Ollama never stops it,
        # so the HTTP read timeout never fires because tokens keep arriving.
        body = {"model": self.model, "stream": True,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "options": {"temperature": 0.1, "num_ctx": self.num_ctx, "num_predict": MAX_TOKENS,
                            "repeat_penalty": 1.15}}
        for attempt in range(2):
            r = requests.post(f"{self.host}/api/chat", json=body, stream=True, timeout=300)
            # A 5xx usually means the model runner crashed while loading; Ollama restarts it.
            if r.status_code < 500 or attempt == 1:
                r.raise_for_status()
                return r
            r.close()
            time.sleep(3)
        raise RuntimeError("unreachable")

    def stream(self, system: str, user: str) -> Iterator[str]:
        start = time.monotonic()
        with self._post(system, user) as r:
            for line in r.iter_lines():
                if time.monotonic() - start > MAX_SECONDS:
                    # Closing the response makes Ollama abort the generation.
                    raise GenerationTimeout(f"stopped after {MAX_SECONDS}s")
                if not line:
                    continue
                chunk = json.loads(line)
                if "error" in chunk:
                    raise RuntimeError(chunk["error"])
                piece = chunk.get("message", {}).get("content", "")
                if piece:
                    yield piece
                if chunk.get("done"):
                    break
