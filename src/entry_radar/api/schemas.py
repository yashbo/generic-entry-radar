"""Response models. These define the public API contract and the OpenAPI docs."""
from __future__ import annotations

from datetime import date

from pydantic import BaseModel, Field


class DrugSummary(BaseModel):
    appl_no: str = Field(description="NDA application number")
    trade_name: str
    ingredient: str
    applicant: str
    status: str = Field(description="Protected, Carve-out possible now, Open, or Generic approved")
    main_barrier: str
    entry_all_listed: date | None = Field(None, description="Conservative generic-entry date (all listed protection)")
    entry_with_carveout: date | None = Field(None, description="Entry date if method-of-use protection is carved out")
    years_to_entry: float | None = None
    p_generic: float | None = Field(None, description="Model estimate (0-100) that a generic follows within 2 years")
    partd_spend_m: float | None = Field(None, description="Medicare Part D brand spend, USD millions")
    piv_challenged: bool = Field(description="A Paragraph IV patent challenge is on file")


class DrugPage(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[DrugSummary]


class DrugDetail(DrugSummary):
    facts: dict = Field(description="Full fact sheet given to the explainer: patents, exclusivities, products")
    brief: str = Field(description="Deterministic, code-computed brief the LLM rewrites")


class Explanation(BaseModel):
    appl_no: str
    source: str = Field(description="'stored' (pre-written, re-verified now), 'llm' (generated now) or 'brief' (fallback)")
    text: str = Field(description="Markdown explanation, always ending with the disclaimer")
    verified: bool = Field(description="True when the text passed the fact check against today's data")
    model: str | None = None
    issues: list[str] = Field(default_factory=list)


class Health(BaseModel):
    status: str
    drugs: int
    demo_data: bool
    model_loaded: bool
    llm_available: bool
    llm_provider: str = Field(description="Configured LLM_PROVIDER: ollama, none, anthropic or openai")
