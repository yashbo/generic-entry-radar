"""Application state: the loaded data and the operations the routes expose. No HTTP here."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from entry_radar import attractiveness, explain, explanations, orange_book, radar
from entry_radar.paths import ROOT

DEMO_DIR = ROOT / "tests" / "fixtures" / "orange_book"


@dataclass
class Radar:
    ob: orange_book.OrangeBook
    table: pd.DataFrame
    today: pd.Timestamp
    demo: bool
    store: dict[str, Any]

    @classmethod
    def load(cls, data_dir: Path | None = None, today: pd.Timestamp | None = None) -> Radar:
        real = Path(data_dir) if data_dir else Path(os.environ.get("RADAR_DATA_DIR", orange_book.DEFAULT_DIR))
        demo = not (real / "products.txt").exists()
        today = today if today is not None else pd.Timestamp.today().normalize()
        with_model = attractiveness.MODEL_PATH.exists()
        ob, table = radar.build_table(DEMO_DIR if demo else real, today, with_model=with_model)
        return cls(ob, table, today, demo, explanations.load())

    # -- queries
    def list_drugs(self, status: str | None, q: str | None, challenged: bool | None,
                   sort: str, limit: int, offset: int) -> tuple[int, pd.DataFrame]:
        t = self.table
        if status:
            t = t[t["status"] == status]
        if challenged is not None:
            t = t[t["piv_first_date"].notna() == challenged]
        if q:
            needle = q.lower()
            t = t[t["trade_name"].str.lower().str.contains(needle, regex=False)
                  | t["ingredient"].str.lower().str.contains(needle, regex=False)]
        t = t.sort_values(sort, na_position="last", kind="stable")
        return len(t), t.iloc[offset: offset + limit]

    def facts(self, appl_no: str) -> dict[str, Any] | None:
        if appl_no not in set(self.table["appl_no"]):
            return None
        return radar.full_facts(self.ob, self.table, appl_no)

    def explain(self, appl_no: str, generate: bool) -> dict[str, Any] | None:
        facts = self.facts(appl_no)
        if facts is None:
            return None
        stored, _ = explanations.current(self.store, facts, self.today)
        if stored:
            return {"source": "stored", "text": stored["text"], "verified": True, "model": stored["model"], "issues": []}
        if generate and explain.available()[0]:
            text, report = explain.explain_checked(facts)
            return {"source": "brief" if report["fallback"] else "llm", "text": text,
                    "verified": not report["fallback"], "model": explain.provider().model, "issues": report["issues"]}
        return {"source": "brief", "text": explain.brief_as_markdown(facts), "verified": True, "model": None, "issues": []}


def summary_record(row: pd.Series) -> dict[str, Any]:
    def d(v: Any):
        return v.date() if pd.notna(v) else None

    def f(v: Any):
        return None if pd.isna(v) else float(v)

    return {
        "appl_no": row["appl_no"], "trade_name": row["trade_name"], "ingredient": row["ingredient"],
        "applicant": row["applicant"], "status": row["status"], "main_barrier": row["main_barrier"],
        "entry_all_listed": d(row["entry_all_listed"]), "entry_with_carveout": d(row["entry_with_carveout"]),
        "years_to_entry": f(row["years_to_entry"]), "p_generic": f(row["p_generic"]),
        "partd_spend_m": f(row["partd_spend_m"]), "piv_challenged": bool(pd.notna(row["piv_first_date"])),
    }

