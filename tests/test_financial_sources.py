from datetime import date
from unittest.mock import Mock

import pandas as pd
import pytest
import yfinance

from stock_agent import data_sources as data


def test_yahoo_matches_annual_periods(monkeypatch):
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    stock = Mock()
    monkeypatch.setattr(yfinance, "Ticker", lambda ticker: stock)
    end, prior = pd.to_datetime(["2025-01-31", "2024-01-31"])
    stock.get_income_stmt.return_value = pd.DataFrame({
        end: {"TotalRevenue": 120, "DilutedEPS": float("nan")},
        prior: {"TotalRevenue": 100},
    })
    stock.get_balance_sheet.return_value = pd.DataFrame({prior: {"LongTermDebt": 99}})
    stock.get_cash_flow.return_value = pd.DataFrame({end: {"CapitalExpenditure": -5}})
    stock.get_info.return_value = {"financialCurrency": "USD"}
    rows, facts = data.financial_data("NVDA", 2025, False, date.today().isoformat())
    assert rows[0]["publication_unverified"] and facts["filed"] is None
    assert facts["previous_revenue"] == 100 and facts["revenue"] == 120
    assert facts["long_term_debt"] is None and facts["diluted_eps"] is None
    assert facts["capex"] == 5
    _, latest = data.financial_data("NVDA", None, False, date.today().isoformat())
    assert latest["fiscal_year"] == 2025 and latest["revenue"] == 120


def test_yahoo_historical_cutoff(monkeypatch):
    monkeypatch.setenv("SEC_USER_AGENT", " ")
    with pytest.raises(data.DataError, match="historical"):
        data.financial_data("NVDA", 2025, False, "2025-02-28")


def test_sec_when_configured(monkeypatch):
    monkeypatch.setenv("SEC_USER_AGENT", "Test contact@example.com")
    fetch = Mock(return_value={})
    monkeypatch.setattr(data, "_get", fetch)
    assert data.financial_data("NVDA", 2025, False, "2025-02-28") == ([], None)
    assert fetch.call_args.args[1]["User-Agent"] == "Test contact@example.com"


def test_release_dates_require_exact_source_and_as_of():
    doc = "3d6d4b167a102754a2d1b4ea57224b7891d18c5699f208497b1e32e52ad2eff9"
    assert data.release_match("MSFT", "2025-06-30", "2025-07-30", document_id=doc)
    assert not data.release_match("MSFT", "2025-06-30", "2025-07-29", document_id=doc)
    assert not data.release_match("MSFT", "2025-06-30", "2025-07-30", document_id="other")
    facts = dict(currency="USD", revenue=331839000000, net_income=133749000000,
                 diluted_eps=17.95, operating_cash_flow=182935000000, capex=115948000000)
    assert data.release_match("MSFT", "2026-06-30", "2026-08-01", facts=facts)["published"] == "2026-07-29"
    assert not data.release_match("MSFT", "2026-06-30", "2026-08-01", facts=dict(facts, capex=1))
    assert not data.release_match("IBM", "2026-06-30", "2026-08-01", facts=facts)
