from langgraph.checkpoint.memory import InMemorySaver
from stock_agent.graph import build_graph, initial, fixture_model
from stock_agent.data_sources import industry_data


def test_industry_alias_and_cutoff():
    def lookup(day):
        return industry_data("NVDA", "Semiconductors", "Global", day, True)[0]
    assert lookup("2025-02-28")[0]["published"] == "2025-02-27"
    assert not lookup("2025-02-26")


def test_missing_and_mistyped_citations_preserve_supported_sections(tmp_path):
    def model(state):
        response = fixture_model(state)
        call = response.tool_calls[0]
        if call["name"] == "submit_report":
            sections = call["args"]["sections"]
            sections["industry"] = {"finding": "Unsupported growth claim.", "evidence_ids": []}
            sections["valuation_technical"]["evidence_ids"] = ["E-mistyped"]
        return response

    state = initial("NVDA", 2025, "2025-02-28", "5 years", "demo")
    graph = build_graph(InMemorySaver(), tmp_path / "reports.db", model=model)
    result = graph.invoke(state, {"configurable": {"thread_id": state["run_id"]}})
    draft = result["__interrupt__"][0].value["draft"]
    assert result["count"] == 7
    assert draft["suitability"] == "Insufficient evidence"
    assert draft["sections"]["business"]["evidence_ids"]
    for name in ("industry", "valuation_technical"):
        assert draft["sections"][name]["finding"].startswith("Unavailable")
        assert draft["sections"][name]["evidence_ids"] == []


def test_apple_and_microsoft_annual_reports(tmp_path):
    from stock_agent.data_sources import financial_data, report_chunks
    from stock_agent.historical import COMPANIES
    for name, ticker, revenue, eps in (("Apple", "AAPL", 416161000000, 7.46),
                                       ("Microsoft", "MSFT", 281724000000, 13.64)):
        assert financial_data(ticker, 2025, True, "2025-02-28") == ([], None)
        assert report_chunks(ticker, 2025, "", True, "2025-02-28") == ([], None)
        assert financial_data(ticker, 2024, True, "2025-12-31") == ([], None)
        for mode in ("demo", "fixture-test"):
            state = initial(name, 2025, COMPANIES[ticker]["default_date"], "5 years", mode)
            assert state["ticker"] == ticker
            graph = build_graph(InMemorySaver(), tmp_path / "reports.db", model=fixture_model)
            result = graph.invoke(state, {"configurable": {"thread_id": state["run_id"]}})
            assert result["status"] == "review"
            assert result["financials"]["revenue"] == revenue
            assert result["financials"]["diluted_eps"] == eps
            assert result["prices"]["simulation"] is True
            assert {row["kind"] for row in result["evidence"]} == {
                "company_report", "financials", "industry", "prices", "metrics"}
            assert name in result["draft"]["sections"]["business"]["finding"]
            assert result["draft"]["suitability"] == "Insufficient evidence"


def test_custom_symbol_routes_by_mode(tmp_path, monkeypatch):
    from stock_agent import data_sources as data
    from unittest.mock import Mock
    from datetime import date

    for mode, offline in (("fixture-test", True), ("demo", False)):
        fetch = Mock(return_value=([], None))
        monkeypatch.setattr(data, "report_chunks", fetch)
        financials = Mock(return_value=([], None))
        monkeypatch.setattr(data, "financial_data", financials)
        prices = Mock(return_value=([], None))
        monkeypatch.setattr(data, "price_data", prices)
        state = initial("ibm", 2025, date.today(), "5 years", mode)
        graph = build_graph(InMemorySaver(), tmp_path / "db", model=fixture_model)
        graph.invoke(state, {"configurable": {"thread_id": state["run_id"]}})
        assert fetch.call_args.args[3] is offline
        financials.assert_called_once_with("IBM", 2025, offline, state["as_of"])
        prices.assert_called_once_with("IBM", state["as_of"], offline)
