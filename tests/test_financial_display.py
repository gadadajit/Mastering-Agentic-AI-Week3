import json

from stock_agent.financial_display import financial_finding, financial_rows, history_rows, summary


def test_archived_excerpt_recovers_cited_data():
    facts = {"currency": "USD", "revenue": 1200000000, "previous_revenue": 1000000000}
    evidence = [{"kind": "financials", "id": "a", "excerpt": "Yahoo snapshot. " + json.dumps(facts)}]
    section = {"finding": 'Source excerpt: Yahoo snapshot. {"currency": "US', "evidence_ids": ["a"]}
    text, recovered = financial_finding(section, evidence)
    assert recovered == facts
    assert "$1.20B" in text and "+20.0%" in text and "{" not in text
    section["finding"] = "Revenue grew as demand increased."
    assert financial_finding(section, evidence) == (section["finding"], facts)


def test_cash_flow_handles_negative_capex_and_missing_data():
    facts = {"currency": "USD", "operating_cash_flow": 2000000, "capex": -3000000}
    assert financial_rows(facts)[-1] == {"Measure": "Free cash flow", "Amount": "−$1.00M"}
    assert "−$1.00M" in summary(facts)
    del facts["capex"]
    assert len(financial_rows(facts)) == 1
    assert "free cash flow" not in summary(facts)


def test_annual_table_formats_percent_and_missing_values():
    row, = history_rows({"currency": "USD", "annual_history": [
        {"net_margin_pct": 0, "diluted_eps": 2.4, "free_cash_flow": 3000000}]})
    assert row["Net margin"] == "0.00%"
    assert row["Diluted EPS"] == "$2.40"
    assert row["Revenue"] == "—"
    assert row["Free cash flow"] == "$3.00M"
