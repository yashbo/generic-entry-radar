"""Regression suite for the GenAI guardrail. Needs no LLM, no network and no API key.

It replays the answers the model wrote earlier (data/explanations.json, data/explainer_eval.json) through the
current fact checker, and corrupts each of them to prove the checker still catches invented facts. If someone
loosens grounding.py or changes how briefs are built, these fail.

Run: pytest -m regression
"""
import json
import re

import pandas as pd
import pytest

from entry_radar import explanations, grounding, orange_book, radar
from entry_radar.paths import ROOT

pytestmark = pytest.mark.regression

STORE = explanations.load()
if not STORE or not (orange_book.DEFAULT_DIR / "products.txt").exists():
    pytest.skip("needs the committed Orange Book snapshot and stored answers", allow_module_level=True)

GENERATED = pd.Timestamp(max(e["generated"] for e in STORE.values()))  # data as of when the answers were written


@pytest.fixture(scope="module")
def world():
    ob, table = radar.build_table(orange_book.DEFAULT_DIR, GENERATED)
    return ob, table


def test_stored_answers_still_verify(world):
    ob, table = world
    failed = []
    for appl_no in STORE:
        facts = radar.full_facts(ob, table, appl_no)
        entry, report = explanations.current(STORE, facts, GENERATED)
        if entry is None:
            failed.append((appl_no, report["issues"][:2]))
    # 7 answers quote a likelihood that moved a point when scoring switched to the data's own date; they are
    # hidden until regenerated (see docs/ml.md). Anything beyond that is a regression.
    assert len(failed) <= 7, f"{len(failed)} of {len(STORE)} stored answers no longer verify: {failed[:3]}"
    assert all("percentages" in str(f[1]) for f in failed), f"unexpected failure kinds: {failed}"


def _mutations(text: str):
    """Corruptions that a hallucinating model produces. Each returns None when it does not apply."""
    yield "fake patent", re.sub(r"\b\d{1,2},\d{3},\d{3}\b|\b\d{7,8}\b", "9,999,999", text, count=1) if re.search(
        r"\b\d{1,2},\d{3},\d{3}\b|\b\d{7,8}\b", text) else None
    yield "fake exclusivity code", text.replace("**Barriers:**", "**Barriers:** Exclusivity EX-485 applies.", 1)
    yield "wrong date", re.sub(r"\b20\d\d-\d\d-\d\d\b", "2099-01-01", text, count=1) if re.search(
        r"\b20\d\d-\d\d-\d\d\b", text) else None
    yield "invented percentage", text.replace("**Bottom line:**", "**Bottom line:** (87.3% certain)", 1)


def test_checker_catches_every_injected_hallucination(world):
    ob, table = world
    missed = []
    n = 0
    for appl_no, e in STORE.items():
        facts = radar.full_facts(ob, table, appl_no)
        brief = e["brief"]
        for kind, bad in _mutations(e["text"]):
            if bad is None or bad == e["text"]:
                continue
            n += 1
            if grounding.check(bad, facts, brief, GENERATED)["pass"]:
                missed.append((appl_no, kind))
    assert n > 500, "mutations did not apply, the test is vacuous"
    assert not missed, f"guardrail missed {len(missed)} of {n} injected errors: {missed[:5]}"


def test_checker_never_loosens_on_recorded_eval_runs(world):
    """Re-score the earlier model-evaluation outputs. The checker may get stricter over time (some answers that
    passed in older runs now fail, e.g. an exclusivity bullet the brief never had), but it must never get looser:
    every answer once rejected must still be rejected."""
    ob, table = world
    for path in (ROOT / "data").glob("explainer_eval*.json"):
        results = json.loads(path.read_text())["results"]
        for r in results:
            if r["timed_out"]:
                continue
            facts = radar.full_facts(ob, table, r["appl_no"])
            verdict = grounding.check(r["text"], facts, r["brief"], GENERATED)["pass"]
            if not r["pass"]:
                assert not verdict, f"{path.name}: {r['drug']} was rejected before but now passes (checker got looser)"
