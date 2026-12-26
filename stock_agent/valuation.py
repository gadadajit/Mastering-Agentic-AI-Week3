"""Illustrative equity DCF, independent of model-supplied inputs."""
from datetime import date
from math import isfinite

# Five explicit forecast years followed by constant growth. These are
# sensitivity assumptions, not estimates of an issuer's cost of equity.
SCENARIOS = (("Bear", -0.02, 0.12, 0.01), ("Base", 0.04, 0.10, 0.02),
             ("Bull", 0.08, 0.09, 0.025))


def scenario(fcf_per_share, close, name, growth, discount, terminal):
    if not discount > terminal or min(close, fcf_per_share) <= 0:
        raise ValueError("Invalid equity DCF assumptions")
    forecast = [fcf_per_share * (1 + growth)**year for year in range(1, 6)]
    explicit = sum(cf / (1 + discount)**year for year, cf in enumerate(forecast, 1))
    residual = forecast[-1] * (1 + terminal) / (discount - terminal) / (1 + discount)**5
    value = explicit + residual
    return {"case": name, "growth_pct": growth*100, "discount_pct": discount*100,
            "terminal_growth_pct": terminal*100, "value_per_share": round(value, 4),
            "margin_of_safety_pct": round(100*(value-close)/value, 2),
            "terminal_share_pct": round(100*residual/value, 1)}


def equity_dcf(financials, prices, profile, as_of):
    f, p, info = financials or {}, prices or {}, profile or {}
    if any(row.get("simulation") for row in (f, p, info)):
        return {"reason": "Simulated data cannot support a live valuation."}
    sector = info.get("sector")
    if not sector or info.get("quote_type") != "EQUITY" or sector in ("Financial Services", "Real Estate"):
        return {"reason": "The cash flow model requires an identified nonfinancial operating company outside real estate."}
    if not (f.get("currency") == p.get("currency") == info.get("quote_currency") == "USD"):
        return {"reason": "The model requires matching USD statements and share prices."}
    try:
        day = date.fromisoformat(as_of)
        close_day = date.fromisoformat(p["dates"][-1])
        end = date.fromisoformat(f["period_end"])
        if not (0 <= (day-close_day).days <= 7 and 0 <= (close_day-end).days <= 550
                and info["retrieved"] == as_of and p.get("split_dates") is not None
                and not any(str(close_day) < split <= as_of for split in p["split_dates"])):
            raise ValueError
    except (KeyError, ValueError, TypeError, IndexError):
        return {"reason": "Recent aligned annual results, share count, prices and split history are required."}
    cash, capex = f.get("operating_cash_flow"), f.get("capex")
    shares, close = info.get("shares_outstanding"), p.get("raw_close")
    if not all(type(x) in (int, float) and isfinite(x) for x in (cash, capex, shares, close)) or min(shares, close) <= 0:
        return {"reason": "Operating cash flow, capital spending, outstanding shares or closing price is missing or invalid."}
    free = cash - abs(capex)
    if free <= 0:
        return {"reason": "Annual free cash flow is nonpositive. A turnaround forecast would require additional assumptions."}
    return {"currency": "USD", "period_end": str(end), "price_date": str(close_day),
            "close": close, "shares": shares, "free_cash_flow": free,
            "method": "Five-year equity DCF using operating cash flow less capex as a proxy. Assumes zero net borrowing, constant shares and no preferred distributions. Illustrative rates only.",
            "scenarios": [scenario(free/shares, close, *case) for case in SCENARIOS]}
