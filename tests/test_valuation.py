import pytest
from stock_agent.valuation import scenario, equity_dcf
from stock_agent.tools import invoke_tool
from stock_agent.financial_display import unpack

F = dict(currency="USD", period_end="2025-12-31", operating_cash_flow=1200, capex=-200)
P = dict(currency="USD", raw_close=100, dates=["2026-03-10"], split_dates=[])
PROFILE = dict(id="profile", retrieved="2026-03-11", sector="Technology", quote_type="EQUITY",
               shares_outstanding=100, quote_currency="USD")


def test_flat_perpetuity_and_margin_definition():
    flat = scenario(10, 75, "flat", 0, .10, 0)
    assert flat["value_per_share"] == 100
    assert flat["margin_of_safety_pct"] == 25
    assert scenario(10, 120, "flat", 0, .10, 0)["margin_of_safety_pct"] == -20
    with pytest.raises(ValueError):
        scenario(10, 120, "flat", 0, .10, .10)


def test_calculation_sources_and_order():
    ctx = dict(live=True, automatic=True, demo=False, ticker="TEST", prices=dict(P, adjusted_close=[100]),
               financials=F, profile=PROFILE, input_ids=["annual", "quote"], as_of=PROFILE["retrieved"])
    rows, _ = invoke_tool("calculate_metrics", {}, ctx)
    assert rows[-1]["kind"] == "dcf"
    assert rows[-1]["input_ids"] == ["annual", "quote", "profile"]
    result = unpack(rows[-1]["excerpt"])
    assert result["free_cash_flow"] == 1000
    bear, base, bull = result["scenarios"]
    assert bear["value_per_share"] < base["value_per_share"] < bull["value_per_share"]
    assert 0 < base["terminal_share_pct"] < 100


@pytest.mark.parametrize("changes", [
    {"financials": dict(F, capex=1500)}, {"financials": dict(F, currency="EUR")},
    {"profile": dict(PROFILE, sector="Financial Services")}, {"profile": None},
    {"prices": dict(P, dates=["2025-12-20"])}, {"profile": dict(PROFILE, shares_outstanding=0)},
    {"prices": dict(P, split_dates=["2026-03-11"])}, {"prices": dict(P, simulation=True)},
])
def test_unsupported_scenarios_withheld(changes):
    inputs = dict(financials=F, prices=P, profile=PROFILE, as_of=PROFILE["retrieved"])
    assert equity_dcf(**{**inputs, **changes})["reason"]


def test_earnings_conversion_uses_positive_denominators():
    from stock_agent.metrics import calculate
    results = calculate(None, dict(F, net_income=1000))
    assert results["earnings_cash_conversion"]["value"] == 1.2
    assert results["free_cash_flow_to_earnings"]["value"] == 1
    assert results["capital_spending_share"]["value"] == 16.6667
    assert "earnings_cash_conversion" not in calculate(None, dict(F, net_income=-1))
