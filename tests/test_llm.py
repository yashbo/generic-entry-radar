"""LLM provider layer. No network and no keys: HTTP calls are mocked."""
import pandas as pd
import pytest

from entry_radar import entry, explain, llm, orange_book
from entry_radar.llm import hosted
from entry_radar.llm.base import LLMProvider, ProviderUnavailable
from entry_radar.paths import ROOT

OB = orange_book.load(ROOT / "tests" / "fixtures" / "orange_book")
FACTS = entry.drug_facts(OB, entry.build_entry_table(OB, today=pd.Timestamp("2026-11-26")), "000001")


class FakeProvider:
    name, model = "fake", "fake-1"

    def __init__(self, *answers):
        self.answers = list(answers)

    def available(self):
        return True, "ok"

    def stream(self, system, user):
        assert "Brief:" in user and "Use only the brief" in system
        yield self.answers.pop(0)


def test_default_provider_is_ollama(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    assert llm.get_provider().name == "ollama"


def test_unknown_provider_rejected(monkeypatch):
    with pytest.raises(ValueError):
        llm.get_provider("nonsense")


def test_providers_satisfy_the_interface(monkeypatch):
    for name in ("ollama", "none", "anthropic", "openai"):
        assert isinstance(llm.get_provider(name), LLMProvider)


def test_hosted_backends_need_a_key_and_never_call_out_without_one(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    for p in (hosted.AnthropicProvider(), hosted.OpenAIProvider()):
        ok, msg = p.available()
        assert not ok and "API_KEY" in msg
        with pytest.raises(ProviderUnavailable):
            list(p.stream("s", "u"))


def test_anthropic_request_shape(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    sent = {}

    class Resp:
        def raise_for_status(self): ...
        def json(self): return {"content": [{"type": "text", "text": "hello"}]}

    def fake_post(url, headers, json, timeout):
        sent.update(url=url, headers=headers, body=json)
        return Resp()

    monkeypatch.setattr(hosted.requests, "post", fake_post)
    assert "".join(hosted.AnthropicProvider().stream("sys", "usr")) == "hello"
    assert sent["url"].endswith("/v1/messages") and sent["headers"]["x-api-key"] == "test-key"
    assert sent["body"]["system"] == "sys" and sent["body"]["messages"][0]["content"] == "usr"


def test_openai_request_shape(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    sent = {}

    class Resp:
        def raise_for_status(self): ...
        def json(self): return {"choices": [{"message": {"content": "hi"}}]}

    monkeypatch.setattr(hosted.requests, "post", lambda url, headers, json, timeout: sent.update(url=url, h=headers) or Resp())
    assert "".join(hosted.OpenAIProvider().stream("s", "u")) == "hi"
    assert sent["url"].endswith("/chat/completions") and sent["h"]["Authorization"] == "Bearer test-key"


def test_no_provider_falls_back_to_the_verified_brief():
    text, report = explain.explain_checked(FACTS, prov=llm.get_provider("none"))
    assert report["fallback"] and text == explain.brief_as_markdown(FACTS)


def test_guardrail_applies_to_any_provider():
    bad = FakeProvider("**Bottom line:** entry on 2031-03-01.", "* Exclusivity code EX-485 applies.")
    text, report = explain.explain_checked(FACTS, prov=bad)
    assert report["fallback"] and report["attempts"] == 2 and text == explain.brief_as_markdown(FACTS)


def test_good_answer_from_a_provider_passes():
    good = FakeProvider("**Bottom line:** Generic entry is expected on 2033-08-15.\n"
                        "* Method-of-use patents (9000002) run to 2033-08-15.\n"
                        "* Compound patents (9000001) run to 2031-03-01.")
    text, report = explain.explain_checked(FACTS, prov=good)
    assert not report["fallback"] and text.endswith(explain.DISCLAIMER)
