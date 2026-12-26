"""Presentation helpers shared by new drafts and archived financial evidence."""
import json
import math


def unpack(text):
    """Recover the provider payload even when an older finding was truncated."""
    if isinstance(text, dict):
        return text
    if not isinstance(text, str) or "{" not in text:
        return {}
    try:
        data, _ = json.JSONDecoder().raw_decode(text[text.index("{"):])
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def amount(value, currency, per_share=False):
    if not isinstance(value, (float, int)) or not math.isfinite(value):
        return "—"
    prefix = "$" if currency == "USD" else f"{currency} " if currency and currency != "unknown" else ""
    sign = "−" if value < 0 else ""
    size = abs(value)
    if not per_share:
        for divisor, suffix in ((1e12,"T"), (1e9,"B"), (1e6,"M"), (1e3,"K")):
            if size >= divisor:
                return f"{sign}{prefix}{size/divisor:,.2f}{suffix}"
    return f"{sign}{prefix}{size:,.2f}"


def financial_rows(facts):
    currency = facts.get("currency")
    cash, capex = facts.get("operating_cash_flow"), facts.get("capex")
    free = cash - abs(capex) if cash is not None and capex is not None else None
    values = [
        ("Revenue", facts.get("revenue")), ("Previous year’s revenue", facts.get("previous_revenue")),
        ("Net income", facts.get("net_income")), ("Diluted EPS", facts.get("diluted_eps")),
        ("Operating cash flow", cash), ("Capital expenditure", capex),
        ("Free cash flow", free), ("Cash and equivalents", facts.get("cash")),
        ("Long-term debt", facts.get("long_term_debt")),
    ]
    return [{"Measure": label, "Amount": amount(value, currency, label == "Diluted EPS")}
            for label, value in values if value is not None]


def summary(facts):
    revenue, prior = facts.get("revenue"), facts.get("previous_revenue")
    cash, capex = facts.get("operating_cash_flow"), facts.get("capex")
    currency = facts.get("currency")
    sentences = []
    if revenue is not None:
        growth = f", a change of {(revenue/prior - 1)*100:+.1f}% from the prior year" if prior and prior > 0 else ""
        sentences.append(f"Annual revenue was {amount(revenue, currency)}{growth}.")
    if cash is not None and capex is not None:
        free = cash - abs(capex)
        sentences.append(f"Operating cash flow of {amount(cash, currency)} less {amount(abs(capex), currency)} "
                         f"in capital spending resulted in {amount(free, currency)} of free cash flow.")
    return " ".join(sentences) or "A complete financial summary is unavailable."


def financial_finding(section, evidence):
    text = section["finding"]
    rows = [e for e in evidence if e["kind"] == "financials" and e["id"] in section["evidence_ids"]]
    facts = unpack(rows[0]["excerpt"]) if rows else {}
    if isinstance(text, dict) or (isinstance(text, str) and '{"' in text.replace(" ", "").replace("\n", "")):
        facts = facts or unpack(text)
        text = summary(facts)
    return text, facts


def metric_rows(metrics):
    labels = {"fy_pe":"Fiscal year P/E", "diluted_eps_cagr":"Diluted EPS CAGR",
              "sma50":"50-day average", "sma200":"200-day average", "rsi14":"14-day RSI",
              "revenue_cagr":"Revenue CAGR"}
    rows = []
    for key, item in metrics.items():
        value = item.get("value")
        unit = item.get("unit", "")
        result = f"{value:,.2f} {unit}".strip() if value is not None else "Unavailable"
        rows.append({"Metric": labels.get(key, key.replace("_", " ").capitalize()),
                     "Value": result, "Basis": item.get("reason") or item.get("formula", "")})
    return rows


def history_rows(facts):
    currency = facts.get("currency")
    def percent(value):
        return f"{value:.2f}%" if value is not None else "—"

    return [
        {"Year ended": row.get("period_end"),
         "Revenue": amount(row.get("revenue"), currency),
         "Diluted EPS": amount(row.get("diluted_eps"), currency, per_share=True),
         "Net margin": percent(row.get("net_margin_pct")),
         "Free cash flow": amount(row.get("free_cash_flow"), currency),
         "Free cash flow margin": percent(row.get("free_cash_flow_margin_pct"))}
        for row in facts["annual_history"]
    ]
