from unittest.mock import Mock
from datetime import date

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from stock_agent import graph


def test_repeating_live_tool_preserves_evidence(tmp_path, monkeypatch):
    def repeat(state):
        return AIMessage(content="", tool_calls=[{
            "id": str(state["count"]), "name": "get_financials", "args": {}
        }])

    row = graph.data.evidence("financials", "MSFT", "Annual revenue", publication_unverified=True)
    fetch = Mock(return_value=([row], {"revenue": 100}))
    monkeypatch.setattr(graph.data, "financial_data", fetch)
    state = graph.initial("Microsoft", 2025, date.today(), "5 years")
    agent = graph.build_graph(InMemorySaver(), tmp_path / "test.db", model=repeat)
    result = agent.invoke(state, {"configurable":{"thread_id":state["run_id"]}})
    fetch.assert_called_once_with("MSFT", 2025, False, state["as_of"])
    draft = result["__interrupt__"][0].value["draft"]
    assert result["count"] < graph.MAX_STEPS
    assert draft["partial"] and draft["suitability"] == "Insufficient evidence"
    assert draft["sections"]["financials"]["evidence_ids"] == [row["id"]]
    assert "Annual revenue" in draft["sections"]["financials"]["finding"]


def test_failed_sources_do_not_block_submission():
    state = graph.initial("Apple", 2025, date.today(), "5 years")
    assert state["ticker"] == "AAPL"
    for tool in ("search_company_reports", "search_industry_data", "get_financials", "get_price_history"):
        state["trace"] = graph.step(state, "tool", tool=tool, result="error")
    assert graph.available_tools(state) == {"calculate_metrics", "submit_report"}
    state["trace"] = graph.step(state, "tool", tool="calculate_metrics", result="ok")
    assert graph.available_tools(state) == {"submit_report"}


def test_partial_report_has_cited_downside_scenarios():
    import json
    state = graph.ticker_research("MSFT")
    state["evidence"] = [
        graph.data.evidence("financials", "MSFT", json.dumps({
            "operating_cash_flow": 1000000, "capex": -1500000, "currency": "USD"})),
        graph.data.evidence("peer_comparison", "MSFT", json.dumps({
            "company": {"ticker": "MSFT", "trailing_pe": 40}, "peer_median_trailing_pe": 30}))]
    draft = graph.fallback(state, "Model unavailable")
    risks = draft["sections"]["risks"]
    assert risks["evidence_ids"] == [e["id"] for e in state["evidence"]]
    assert "−$500.00K" in risks["finding"] and "25.0%" in risks["finding"]
    assert risks["monitor"] and risks["counterpoint"]
    assert draft["partial"] and draft["risk_class"] == "Unknown"


def test_risk_fallback_requires_relevant_data():
    from stock_agent.risks import downside_scenarios
    rows = [graph.data.evidence("financials", "MSFT", '{"operating_cash_flow": 10}'),
            graph.data.evidence("financials", "IBM", '{"operating_cash_flow": 10, "capex": 5}')]
    risks = downside_scenarios("MSFT", rows)
    assert not risks["evidence_ids"] and "capital spending" in risks["finding"]


def test_catalog_after_market_data_and_missing_risk_retry(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    state = graph.ticker_research("MSFT")
    state["trace"] = [{"event": "tool", "tool": name} for name in (
        "search_company_reports", "get_financials", "get_price_history",
        "get_market_context", "calculate_metrics")]
    call = graph.next_source(state)
    assert call["name"] == "search_industry_data"
    assert call["args"]["industry"] == "cloud infrastructure"
    state["trace"].append({"event": "tool", "tool": call["name"]})
    assert graph.next_source(state) is None
    args = graph.fixture_model(state).tool_calls[0]["args"]
    del args["sections"]["risks"]
    assert "risks" not in graph.complete_risk_retry(args, {})["sections"]
    retry = graph.complete_risk_retry(args, {"tool": "submit_report", "result": "invalid"})
    result = graph.validate(state, graph.invoke_tool("submit_report", retry, {}))
    assert result["suitability"] == "Insufficient evidence"
    assert len(result["sections"]) == 6
