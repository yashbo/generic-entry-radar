"""FastAPI app. Run: `uvicorn entry_radar.api.main:app` or `entry-radar-api`."""
from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from typing import Annotated, Any, AsyncIterator, Literal

from fastapi import FastAPI, HTTPException, Query, Request

from entry_radar import __version__, explain
from entry_radar.api.schemas import DrugDetail, DrugPage, DrugSummary, Explanation, Health
from entry_radar.api.service import Radar, summary_record

log = logging.getLogger("entry_radar.api")

SortField = Literal["trade_name", "entry_all_listed", "entry_with_carveout", "years_to_entry", "p_generic",
                    "partd_spend_m"]


def create_app(radar: Radar | None = None) -> FastAPI:
    """App factory; tests inject a prebuilt `Radar` instead of loading data at startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.radar = radar or Radar.load()
        log.info("loaded %d drugs (demo=%s)", len(app.state.radar.table), app.state.radar.demo)
        yield

    app = FastAPI(
        title="Generic Entry Radar API",
        version=__version__,
        description="Generic-entry estimates for FDA Orange Book NDAs, with fact-checked LLM explanations (dev + GenAI project).",
        lifespan=lifespan,
    )

    def state(request: Request) -> Radar:
        return request.app.state.radar

    @app.get("/health", response_model=Health, tags=["meta"])
    def health(request: Request) -> Health:
        r = state(request)
        return Health(status="ok", drugs=len(r.table), demo_data=r.demo,
                      model_loaded=bool(r.table["p_generic"].notna().any()), llm_available=explain.available()[0],
                      llm_provider=explain.provider().name)

    @app.get("/drugs", response_model=DrugPage, tags=["drugs"])
    def list_drugs(
        request: Request,
        status: str | None = None,
        q: Annotated[str | None, Query(description="Substring of trade name or ingredient")] = None,
        challenged: Annotated[bool | None, Query(description="Only drugs with / without a Paragraph IV challenge")] = None,
        sort: SortField = "entry_all_listed",
        limit: Annotated[int, Query(ge=1, le=500)] = 50,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> DrugPage:
        total, page = state(request).list_drugs(status, q, challenged, sort, limit, offset)
        return DrugPage(total=total, limit=limit, offset=offset,
                        items=[DrugSummary(**summary_record(row)) for _, row in page.iterrows()])

    @app.get("/drugs/{appl_no}", response_model=DrugDetail, tags=["drugs"])
    def get_drug(request: Request, appl_no: str) -> DrugDetail:
        r = state(request)
        facts = r.facts(appl_no)
        if facts is None:
            raise HTTPException(404, f"No NDA {appl_no}")
        row = r.table.loc[r.table["appl_no"] == appl_no].iloc[0]
        # facts holds Timestamps/NaN; round-trip through JSON so the response is plain data
        plain: dict[str, Any] = json.loads(json.dumps(facts, default=str))
        return DrugDetail(**summary_record(row), facts=plain, brief=explain.build_brief(facts))

    @app.post("/drugs/{appl_no}/explain", response_model=Explanation, tags=["genai"])
    def explain_drug(
        request: Request, appl_no: str,
        generate: Annotated[bool, Query(description="Call the local LLM if no verified stored answer exists")] = False,
    ) -> Explanation:
        """Verified explanation: a stored answer if it still passes the fact check today, else (with
        `generate=true` and an LLM available) a fresh fact-checked one, else the deterministic brief."""
        out = state(request).explain(appl_no, generate)
        if out is None:
            raise HTTPException(404, f"No NDA {appl_no}")
        return Explanation(appl_no=appl_no, **out)

    return app


app = create_app()


def run() -> None:
    import uvicorn

    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    uvicorn.run("entry_radar.api.main:app", host=os.environ.get("HOST", "127.0.0.1"),
                port=int(os.environ.get("PORT", "8000")))
