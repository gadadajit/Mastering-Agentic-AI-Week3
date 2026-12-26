from pathlib import Path
from shutil import copyfile
from unittest.mock import Mock

import json
import pytest
from stock_agent.comparables import compare
from streamlit.testing.v1 import AppTest

from stock_agent import graph, run_logging
from stock_agent.repository import reports


@pytest.mark.parametrize("indexed", [True, False])
def test_ticker_only_research(tmp_path, monkeypatch, indexed):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setattr(run_logging, "configure", lambda path: None)
    script = tmp_path / "app.py"
    copyfile(Path(__file__).parents[1] / "app.py", script)
    row = graph.data.evidence("company_report", "IBM", "Business report", fiscal_year=2024)
    search = Mock(return_value=([row] if indexed else [], None))
    monkeypatch.setattr(graph.data, "report_chunks", search)
    def point(symbol, pe):
        return {"ticker":symbol, "trailing_pe":pe, "profit_margin_pct":10,
                "quarter_revenue_growth_pct_yoy":5, "quote_date":"2025-01-01",
                "url":f"https://finance.yahoo.com/quote/{symbol}/"}
    comp = compare(point("IBM",30), [point("ACN",20),point("CTSH",25)])
    comp["scope"] = "Test peer sample"
    peer_row = graph.data.evidence("peer_comparison", "IBM", json.dumps(comp))
    today = graph.date.today().isoformat()
    profile = graph.data.evidence("profile", "IBM", "Technology company", quote_currency="USD",
                                  shares_outstanding=10, quote_type="EQUITY", sector="Technology", industry="IT services", retrieved=today)
    monkeypatch.setattr("stock_agent.tools.market_context", lambda *_: ([peer_row, profile], comp))
    financials = Mock(return_value=([graph.data.evidence("financials", "IBM", "Financials")],
                                  {"revenue": 120, "previous_revenue": 100, "fiscal_year": 2025,
                                   "period_end": today, "currency": "USD", "operating_cash_flow": 50, "capex": 10}))
    monkeypatch.setattr(graph.data, "financial_data", financials)
    prices = Mock(return_value=([graph.data.evidence("prices", "IBM", "Market history")],
                               {"adjusted_close": [100, 110], "currency": "USD", "dates": [today],
                                "raw_close": 110, "split_dates": []}))
    monkeypatch.setattr(graph.data, "price_data", prices)
    sync = Mock(return_value={"status":"ok","namespace":"web-evidence","written":2,
                              "unchanged":0,"older":0})
    if not indexed:
        sync.side_effect = TimeoutError("private provider error")
    monkeypatch.setattr(graph.web_store, "sync", sync)
    def check_sources(state):
        assert state["web_sync"]["status"] == ("ok" if indexed else "error")
        assert "ask_user" not in graph.available_tools(state)
        assert state["metrics"]["revenue_growth"]["value"] == 20
        response = graph.fixture_model(state)
        if indexed:
            args = response.tool_calls[0]["args"]
            sections = args.pop("sections")
            args["thesis"] = sections.pop("thesis")
            args["thesis"]["view"] = "Reviewer conclusion"
            for section in [*sections.values(), args["thesis"]]:
                section["evidence_ids"] = ["S1"]
            args["challenge"] = "Can margins hold?"
            args["checks"] = {k: {"verdict": "qualified", "reason": "One period only", "evidence_ids": ["S1"]}
                              for k in sections}
            return graph.drafting.consolidate(state, sections, args)
        return response
    monkeypatch.setattr(graph, "Provider", lambda: check_sources)
    app = AppTest.from_file(str(script), default_timeout=15).run()
    assert [tab.label for tab in app.tabs] == ["Research", "Approved reports"]
    assert "No approved reports yet" in app.tabs[1].caption[0].value
    assert len(app.text_input) == 1 and not app.selectbox and not app.radio
    assert not app.number_input and not app.date_input and not app.checkbox
    app.button[0].click().run()
    assert app.error and not search.called
    app.text_input[0].set_value(" ibm ")
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert search.call_args.args[:2] == ("IBM", None)
    assert financials.call_args.args[:3] == ("IBM", None, False)
    assert prices.call_args.args == ("IBM", graph.date.today().isoformat(), False)
    assert any("IBM" in item.value for item in app.subheader)
    assert len(app.metric) == 3 and len(app.table) == 1
    assert any("Research recommendation" in x.value for x in app.markdown)
    if indexed:
        assert any("2 updated" in c.value for c in app.caption)
    else:
        assert any("Could not confirm" in w.value for w in app.warning)
    next(b for b in app.button if b.label == "Start research").click().run()
    assert any("Reopened the IBM draft" in info.value for info in app.info)
    assert sync.call_count == search.call_count == financials.call_count == prices.call_count == 1
    next(b for b in app.button if b.label == "Refresh live data").click().run()
    assert not app.exception and not app.error
    assert sync.call_count == search.call_count == financials.call_count == prices.call_count == 2
    next(b for b in app.button if b.label == "Save report").click().run()
    assert not app.exception and app.success
    saved = reports(tmp_path / "data/local/research.sqlite3")[0]
    assert saved["report"]["fiscal_year"] == 2025
    assert saved["report"]["metrics"]["revenue_growth"]["value"] == 20
    assert not app.tabs[0].selectbox
    assert app.tabs[1].selectbox[0].value["report_id"] == saved["report_id"]
    assert "IBM" in app.tabs[1].subheader[0].value
    assert len(app.tabs[1].get("download_button")) == 1
    assert any("Margin of safety" in table.value.columns for table in app.tabs[1].dataframe)
    if indexed:
        assert saved["report"]["research_review"]["challenge"] == "Can margins hold?"
        assert saved["report"]["sections"]["thesis"]["view"] == "Reviewer conclusion"
        assert any(exp.label == "Evidence review by analyst" for exp in app.tabs[1].expander)
    assert sync.call_count == search.call_count == financials.call_count == prices.call_count == 2
