from datetime import date, datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
import yfinance

from stock_agent.comparables import compare, market_context, observation
from stock_agent.metrics import calculate
from stock_agent.graph import available_tools, ticker_research


def test_peer_sensitivity_and_exclusions():
    def point(pe):
        return {"trailing_pe":pe, "quarter_revenue_growth_pct_yoy":None, "profit_margin_pct":None}
    result = compare(point(30), [point(15), point(25), point(None)])
    assert result["peer_median_trailing_pe"] == 20
    assert result["pe_premium_pct"] == 50
    assert result["eps_cagr_for_10pct_price_growth_pct"] == 25.9
    assert "pe_premium_pct" not in compare(point(30), [point(15)])
    assert "pe_premium_pct" not in compare(point(None), [point(15),point(25)])
    assert observation("AAA", {"regularMarketTime":1}, date.today()) is None


def test_profile_and_peers(monkeypatch):
    def ticker(symbol):
        return SimpleNamespace(get_info=lambda: {
            "industryKey":"other" if symbol=="ZZZ" else "services",
            "regularMarketTime":datetime.now(timezone.utc).timestamp(),
            "longBusinessSummary":"Services", "trailingPE":-3 if symbol=="CCC" else 10,
            "revenueGrowth":.2,"profitMargins":.1})
    monkeypatch.setattr(yfinance, "Ticker", ticker)
    industry = Mock(top_companies=pd.DataFrame(index=["AAA","BBB","CCC","ZZZ"]))
    monkeypatch.setattr(yfinance, "Industry", lambda k:industry)
    rows, comp = market_context("AAA", date.today().isoformat())
    assert [e["kind"] for e in rows] == ["profile","peer_comparison"]
    assert [p["ticker"] for p in comp["peers"]] == ["BBB","CCC"]
    assert comp["peers"][1]["trailing_pe"] is None
    assert comp["company"]["profit_margin_pct"] == 10
    assert market_context("AAA","2020-01-01") == ([],None)


def test_trends_and_skipped_sync():
    state = ticker_research("IBM")
    state["trace"] = [{"event":"web_sync","result":"skipped"}]
    assert "get_market_context" in available_tools(state)
    rows = [{"period_end":"2022-12-31", "revenue":100, "diluted_eps":-1},
            {"period_end":"2025-12-31", "revenue":133.1, "diluted_eps":3}]
    metrics = calculate(None, {"annual_history":rows})
    assert metrics["revenue_cagr"]["value"] == pytest.approx(10,abs=.01)
    assert "diluted_eps_cagr" not in metrics


def test_misplaced_thesis_still_requires_valid_evidence():
    from stock_agent.graph import fixture_model, validate, ReportValidationError
    from stock_agent.tools import invoke_tool
    state = ticker_research("IBM")
    state["trace"] = [{"event":"tool", "tool":name} for name in (
        "search_company_reports","get_financials","search_industry_data",
        "get_price_history","calculate_metrics")]
    args = fixture_model(state).tool_calls[0]["args"]
    args["thesis"] = args["sections"].pop("thesis")
    args["thesis"]["evidence_ids"] = ["S1"]
    draft = invoke_tool("submit_report", args, {})
    assert "thesis" in draft["sections"]
    with pytest.raises(ReportValidationError, match="Unknown evidence"):
        validate(state, draft)
    state["evidence"] = [{"kind":"profile", "id":"E-real"}]
    assert validate(state, draft)["sections"]["thesis"]["evidence_ids"] == ["E-real"]


def test_relative_verdict_and_growth_direction():
    import json
    from stock_agent.comparables import apply_comparison
    def point(name, pe, growth):
        return {"ticker": name, "trailing_pe":pe, "quarter_revenue_growth_pct_yoy":growth,
                "profit_margin_pct":12}
    comp = compare(point("TEST",24.28,4.7), [point("A",18,4.6),point("B",19.96,5)])
    draft = {"mode":"live","ticker":"TEST","sections":{
        "industry":{"evidence_ids":["E1"],"finding":"wrong direction"},
        "thesis":{"finding":"Test thesis.","evidence_ids":["E2"]}}}
    apply_comparison(draft, [{"id":"E1","kind":"peer_comparison","excerpt":json.dumps(comp)}])
    sections = draft["sections"]
    assert "broadly in line" in sections["industry"]["view"]
    assert "wrong direction" not in sections["industry"]["finding"]
    assert "19.4%" in sections["valuation_technical"]["finding"]
    assert "27.9% premium" in sections["thesis"]["view"]
    assert sections["thesis"]["evidence_ids"] == ["E2","E1"]
    assert comp["sensitivity"][1]["P/E at peer median"] == "1.3%"
