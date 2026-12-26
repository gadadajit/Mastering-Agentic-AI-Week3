"""Deterministic calculations; no LLM-supplied numeric inputs."""
import math
from datetime import date
import pandas as pd

def calculate(prices, financials):
    out = {}
    def put(name, value, formula, unit, reason=None):
        out[name] = {"value": round(float(value), 4) if value is not None and math.isfinite(float(value)) else None,
                     "formula": formula, "unit": unit, "reason": reason}
    if financials:
        history = financials.get("annual_history", [])
        for key in ("revenue", "diluted_eps"):
            positive = [row for row in history if (row.get(key) or 0) > 0]
            if len(positive) >= 2 and positive[-1] == history[-1]:
                first, last = positive[0], positive[-1]
                years = (date.fromisoformat(last["period_end"]) - date.fromisoformat(first["period_end"])).days / 365.25
                if years >= 1.9:
                    put(key + "_cagr", 100*((last[key]/first[key])**(1/years) - 1),
                        f"Compound annual growth from {first['period_end']} to {last['period_end']}", "%")
        cash, earnings = financials.get("operating_cash_flow"), financials.get("net_income")
        spending = financials.get("capex")
        if cash is not None and earnings is not None and earnings > 0:
            put("earnings_cash_conversion", cash / earnings, "Annual operating cash flow / net income", "x")
            if spending is not None:
                put("free_cash_flow_to_earnings", (cash - abs(spending)) / earnings,
                    "Annual cash flow after capital spending / net income", "x")
        if cash is not None and cash > 0 and spending is not None:
            put("capital_spending_share", 100 * abs(spending) / cash,
                "Capital spending / annual operating cash flow × 100", "%")
        a, b = financials.get("revenue"), financials.get("previous_revenue")
        put("revenue_growth", 100*(a/b-1) if a is not None and b and b>0 else None, "(FY revenue / prior FY revenue - 1) * 100", "%", None if a is not None and b and b>0 else "Aligned FY revenue unavailable")
    else:
        put("revenue_growth", None, "(FY revenue / prior FY revenue - 1) * 100", "%", "Financial data missing")
    if not prices:
        return {**out, **{name: {"value":None,"reason":"No price history"} for name in ("sma50","sma200","rsi14","volatility","max_drawdown","fy_pe")}}
    s = pd.Series(prices["adjusted_close"], dtype=float)
    if s.isna().any() or not (s>0).all(): raise ValueError("Invalid price series")
    for n in (50,200):
        put(f"sma{n}", s.tail(n).mean() if len(s)>=n else None,f"Mean of last {n} adjusted closes",prices["currency"])
    d=s.diff().dropna()
    rsi=None
    if len(d)>=14:
        up=d.clip(lower=0); down=(-d).clip(lower=0)
        g=up.iloc[:14].mean(); l=down.iloc[:14].mean()
        for u,v in zip(up.iloc[14:],down.iloc[14:]): g=(13*g+u)/14; l=(13*l+v)/14
        rsi=50 if g==l==0 else 100 if l==0 else 100-100/(1+g/l)
    put("rsi14",rsi,"Wilder RSI, 14 sessions","0–100")
    returns=s.pct_change().dropna()
    put("volatility",returns.std(ddof=1)*math.sqrt(252)*100 if len(returns)>=20 else None,"Sample daily return SD * sqrt(252) * 100","% annualized")
    put("max_drawdown",100*(s/s.cummax()-1).min() if len(s)>=2 else None,"Minimum (adjusted close / running peak - 1) * 100","%")
    eps=(financials or {}).get("diluted_eps")
    # For current-date live quotes only: accept no split after annual EPS period
    # when complete corporate-action history was retrieved starting before the FY close.
    fiscal_end=(financials or {}).get("period_end")
    basis=prices.get("eps_basis_verified") is True
    if not prices.get("simulation") and fiscal_end and prices.get("dates") and prices.get("split_dates") is not None:
        latest=date.fromisoformat(prices["dates"][-1])
        basis=(0 <= (date.today()-latest).days <= 5 and prices["dates"][0]<=fiscal_end and not any(d>=fiscal_end for d in prices["split_dates"]))
    valid=(eps is not None and eps>0 and prices.get("currency")=="USD" and (financials or {}).get("currency")=="USD"
           and basis and prices.get("raw_close") is not None)
    put("fy_pe",prices["raw_close"]/eps if valid else None,"Unadjusted closing price / last reported full-year GAAP diluted EPS (not TTM)","x",("Synthetic ratio; not actual market valuation" if prices.get("simulation") else None) if valid else "Positive matched-currency EPS and split basis must be verified")
    return out
