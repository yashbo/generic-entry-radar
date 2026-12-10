"""Pre-written, fact-checked AI explanations for the hosted app (which has no LLM).

Generate locally with Ollama:
    python -m entry_radar.explanations --limit 300

Each drug goes through the same pipeline as the app's Explain button (write, fact-check against
the brief, one retry). Only answers that pass are stored, together with the brief they were
checked against. Drugs that fail are logged to `explanation_failures.json` with every attempt's
issues and text. At display time the app checks the stored answer again against today's data
(`current`), so an answer whose dates or numbers have gone stale is not shown.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from pathlib import Path
from typing import Any

import pandas as pd

from entry_radar import explain, grounding
from entry_radar.paths import ROOT

STORE = ROOT / "data" / "explanations.json"
FAILURES = ROOT / "data" / "explanation_failures.json"  # why each failed drug failed, attempt by attempt


def load(path: Path = STORE) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get("explanations", {})


def current(store: dict[str, Any], facts: dict[str, Any], today: pd.Timestamp | None = None):
    """The stored answer for this drug if it still passes the fact check on today's facts, else None.

    Returns (entry, report); entry is None when there is no answer or it no longer checks out."""
    e = store.get(facts["appl_no"])
    if not e:
        return None, None
    brief = explain.build_brief(facts)
    report = grounding.check(e["text"], facts, brief, today)
    status_now = next((ln for ln in brief.splitlines() if ln.startswith("Status:")), "")
    if status_now not in e["brief"]:  # e.g. protection has since ended: the prose would be out of date
        report["pass"] = False
        report["issues"].append("status changed since the answer was written")
    return (e if report["pass"] else None), report


def verified(store: dict[str, Any], ob, table: pd.DataFrame, today: pd.Timestamp | None = None) -> set[str]:
    """NDAs whose stored answer still passes the fact check on today's data (what the app will show)."""
    from entry_radar import radar
    present = set(table["appl_no"])
    return {a for a in store if a in present and current(store, radar.full_facts(ob, table, a), today)[0]}


def pick(table: pd.DataFrame, today: pd.Timestamp, limit: int) -> list[str]:
    """Most useful drugs first: protection ending soon, carve-out now, big Medicare spend, PIV challenge."""
    prot = table[table["status"] == "Protected"]
    soon = prot[prot["entry_all_listed"] <= today + pd.DateOffset(years=5)].sort_values("entry_all_listed")
    carve = table[table["status"] == "Carve-out possible now"].sort_values("partd_spend_m", ascending=False)
    spend = prot.sort_values("partd_spend_m", ascending=False)
    spend = spend[spend["partd_spend_m"] > 0]
    challenged = prot[prot["piv_first_date"].notna()].sort_values("piv_first_date")
    order = pd.concat([soon, carve, spend, challenged])["appl_no"]
    return list(dict.fromkeys(order))[:limit]


def main() -> int:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--redo", action="store_true", help="Regenerate drugs that already have a stored answer")
    ap.add_argument("--model", help=f"Ollama model to write with (default {explain.provider().model}, or OLLAMA_MODEL)")
    ap.add_argument("--only-failed", action="store_true",
                    help="Only retry drugs logged in explanation_failures.json (e.g. with a bigger --model)")
    args = ap.parse_args()
    if args.model:
        os.environ["OLLAMA_MODEL"] = args.model  # read when the provider is built

    from entry_radar import orange_book, radar

    ok, msg = explain.available()
    if not ok:
        print(msg)
        return 1
    today = pd.Timestamp.today().normalize()
    ob, table = radar.build_table(orange_book.DEFAULT_DIR, today)
    store = load()
    failures = load_failures()
    picks = pick(table, today, args.limit)
    if args.only_failed:
        picks = [a for a in failures if a in set(table["appl_no"])]
        print(f"Retrying {len(picks)} failed drugs with {explain.provider().model}")
    stats = {"tried": 0, "passed": 0, "failed": 0, "kept": 0}
    t_start = time.time()
    for i, appl_no in enumerate(picks, 1):
        facts = radar.full_facts(ob, table, appl_no)
        if not args.redo and current(store, facts, today)[0]:
            stats["kept"] += 1
            failures.pop(appl_no, None)
            continue
        stats["tried"] += 1
        text, report = explain.explain_checked(facts)
        print(f"[{i}/{len(picks)}] {facts['trade_name'][:30]:30s} {'FAIL' if report['fallback'] else 'PASS'}",
              flush=True)
        for h in report["history"]:
            if h["issues"]:
                print(f"    attempt {h['attempt']}: " + "; ".join(h["issues"]), flush=True)
        if report["fallback"]:
            stats["failed"] += 1
            store.pop(appl_no, None)  # never keep an answer that no longer matches
            failures[appl_no] = {"trade_name": facts["trade_name"], "brief": explain.build_brief(facts),
                                 "model": explain.provider().model, "generated": today.strftime("%Y-%m-%d"),
                                 "attempts": report["history"]}
            continue
        failures.pop(appl_no, None)
        stats["passed"] += 1
        store[appl_no] = {"trade_name": facts["trade_name"], "text": text, "brief": explain.build_brief(facts),
                          "model": explain.provider().model, "generated": today.strftime("%Y-%m-%d"),
                          "attempts": report["attempts"]}
        if i % 10 == 0:
            _save(store, stats, failures)
    _save(store, stats, failures)
    print(f"\n{stats}  in {time.time() - t_start:.0f}s; {len(store)} answers stored in {STORE}")
    return 0


def load_failures(path: Path = FAILURES) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get("failures", {})


def _save(store: dict[str, Any], stats: dict[str, int], failures: dict[str, Any]) -> None:
    models = sorted({e.get("model", "") for e in store.values()} - {""})
    STORE.write_text(json.dumps({"model": ", ".join(models) or explain.provider().model, "stats": stats, "explanations": store},
                                indent=1, ensure_ascii=False), encoding="utf-8")
    FAILURES.write_text(json.dumps({"model": explain.provider().model, "failures": failures},
                                   indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
