"""LangChain tools. The graph supplies trusted research inputs via RunnableConfig."""
import json
from typing import Literal, get_args

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field

from . import data_sources as data
from .metrics import calculate
from .valuation import equity_dcf
from . import tavily_search
from .comparables import market_context


class Inputs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Question(Inputs):
    question: str = Field(min_length=1)


class Industry(Inputs):
    industry: str
    geography: str


class WebSearch(Inputs):
    focus: Literal["business", "industry", "risks"]


class Finding(Inputs):
    view: str = Field(default="", description="One concise, specific judgment. For thesis, give a research stance.")
    finding: str = Field(description="Evidence, causal explanation, and a counterargument. Cite exact periods.")
    counterpoint: str = Field(default="", description="Strongest opposing interpretation. For thesis, provide distinct bull and bear cases.")
    monitor: str = Field(default="", description="Observable change that would alter this judgment.")
    evidence_ids: list[str]


class Sections(Inputs):
    business: Finding
    industry: Finding
    financials: Finding
    valuation_technical: Finding
    risks: Finding
    thesis: Finding


class Scorecard(Inputs):
    business_quality: str
    financial_strength: str
    growth: str
    valuation: str
    risk: str


Suitability = Literal["Research candidate", "Watchlist", "Outside criteria", "Insufficient evidence"]
RiskClass = Literal["Low", "Moderate", "High", "Unknown"]
SECTIONS = tuple(Sections.model_fields)
SUITABILITY = get_args(Suitability)


class Report(Inputs):
    sections: Sections
    scorecard: Scorecard
    risk_class: RiskClass
    suitability: Suitability
    gaps: list[str]


@tool(args_schema=Question)
def search_company_reports(question: str, config: RunnableConfig):
    """Search indexed company reports in Pinecone. Check each result’s fiscal period."""
    ctx = config["configurable"]["research"]
    return data.report_chunks(ctx["ticker"], ctx["fiscal_year"], question, ctx["demo"], ctx["as_of"])


@tool(args_schema=Inputs)
def get_financials(config: RunnableConfig):
    """Get SEC or Yahoo annual financials. Yahoo publication dates are unverified."""
    ctx = config["configurable"]["research"]
    return data.financial_data(ctx["ticker"], ctx["fiscal_year"], ctx["demo"], ctx["as_of"])


@tool(args_schema=Inputs)
def get_market_context(config: RunnableConfig):
    """Get company activities, same-industry peers, trailing multiples and a growth sensitivity."""
    ctx = config["configurable"]["research"]
    return market_context(ctx["ticker"], ctx["as_of"])


@tool(args_schema=WebSearch)
def search_tavily(focus: str, config: RunnableConfig):
    """Search Tavily for issuer guidance, industry developments or recent risks. Cite original URLs."""
    ctx = config["configurable"]["research"]
    if ctx["demo"] or not ctx.get("live"):
        raise data.DataError("Tavily is only available during live research.")
    return tavily_search.search(ctx["ticker"], ctx["as_of"], focus,
                                ctx.get("industry") or "", ctx.get("seen_urls", ()), ctx.get("seen_titles", ()))


@tool(args_schema=Industry)
def search_industry_data(industry: str, geography: str, config: RunnableConfig):
    """Retrieve dated industry evidence matching the catalog industry and geography."""
    ctx = config["configurable"]["research"]
    return data.industry_data(ctx["ticker"], industry, geography, ctx["as_of"], ctx["demo"])


@tool(args_schema=Inputs)
def get_price_history(config: RunnableConfig):
    """Get historical closing prices through the requested as-of date."""
    ctx = config["configurable"]["research"]
    return data.price_data(ctx["ticker"], ctx["as_of"], ctx["demo"])


@tool(args_schema=Inputs)
def calculate_metrics(config: RunnableConfig):
    """Compute metrics from the cached prices and financials without guessing inputs."""
    ctx = config["configurable"]["research"]
    metrics = calculate(ctx["prices"], ctx["financials"])
    row = data.evidence("metrics", ctx["ticker"], json.dumps(metrics),
                        input_ids=ctx["input_ids"], simulation=ctx["demo"])
    rows = [row]
    if ctx.get("live") and ctx.get("automatic"):
        profile = ctx.get("profile")
        valuation = equity_dcf(ctx["financials"], ctx["prices"], profile, ctx["as_of"])
        inputs = ctx["input_ids"] + ([profile["id"]] if profile else [])
        rows.append(data.evidence("dcf", ctx["ticker"], json.dumps(valuation),
                                  source="Calculated equity scenarios", input_ids=inputs))
    return rows, metrics


@tool(args_schema=Question)
def ask_user(question: str) -> str:
    """Request a targeted clarification before continuing research."""
    if not question.strip():
        raise ValueError("A clarification question is required.")
    return question.strip()[:500]


@tool(args_schema=Report)
def submit_report(sections: Sections, scorecard: Scorecard, risk_class: RiskClass,
                  suitability: Suitability, gaps: list[str]) -> dict:
    """Submit a structured draft for citation validation and human approval."""
    return Report(sections=sections, scorecard=scorecard, risk_class=risk_class,
                  suitability=suitability, gaps=gaps).model_dump()


TOOLS = {item.name: item for item in (
    search_company_reports, get_financials, search_industry_data, get_price_history, get_market_context,
    calculate_metrics, search_tavily, ask_user, submit_report,
)}


def invoke_tool(name: str, args: dict, context: dict):
    selected = TOOLS[name]
    if name == "submit_report" and isinstance(args.get("sections"), dict):
        sections = dict(args["sections"])
        args = dict(args, sections=sections)
        # The nested section is canonical. Never merge claims or citations
        # from an extra top-level copy into it.
        for key in SECTIONS:
            if key in args:
                sections.setdefault(key, args.pop(key))
        # A global source list cannot supply missing section citations.
        ids = args.get("evidence_ids")
        if isinstance(ids, list) and all(isinstance(i, str) and i in context.get("report_ids", ()) for i in ids):
            del args["evidence_ids"]
        if type(args.get("score")) in (int, float):
            del args["score"]  # Only the required named scorecard is used.
    # LangChain skips argument parsing for empty schemas. Enforce those too.
    if selected.args_schema is Inputs:
        Inputs.model_validate(args)
    return selected.invoke(args, config={"configurable": {"research": context}})
