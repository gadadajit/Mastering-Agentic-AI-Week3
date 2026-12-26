"""Limited downside scenarios when the analyst supplied no usable assessment."""
from .comparables import number
from .financial_display import amount, unpack


def downside_scenarios(ticker, evidence):
    findings, monitors, offsets, ids = [], [], [], []
    for row in evidence:
        if row.get("ticker", ticker) != ticker or row.get("simulation"):
            continue
        if row["kind"] != "financials":
            continue
        facts = unpack(row["excerpt"])
        cash = number(facts.get("operating_cash_flow"))
        capex = number(facts.get("capex"))
        if cash is None or capex is None:
            continue
        free = cash - abs(capex)
        period = facts.get("period_end") or row.get("period_end")
        when = f" for the year ended {period}" if period else " in the available annual figures"
        value = amount(free, facts.get("currency"))
        findings.append(
            f"{ticker} had {value} in free cash flow after capital spending{when}. "
            + ("If operating cash flow falls while spending stays fixed, less cash will be available "
               "for debt payments and shareholder distributions." if free > 0 else
               "If operating cash flow continues to fall short of spending or just covers it, "
               "the company may need cash reserves or new financing for other commitments."))
        offsets.append("Higher operating cash flow or lower capital spending would ease funding pressure.")
        monitors.append("Check whether free cash flow declines in the next annual report.")
        ids.append(row["id"])
        break
    for row in evidence:
        if row["kind"] != "peer_comparison" or row.get("ticker", ticker) != ticker or row.get("simulation"):
            continue
        data = unpack(row["excerpt"])
        company = data.get("company") or {}
        pe = number(company.get("trailing_pe"))
        median = number(data.get("peer_median_trailing_pe"))
        if company.get("ticker") != ticker or not pe or not median or not pe > median > 0:
            continue
        when = f" on {company['quote_date']}" if company.get("quote_date") else ""
        findings.append(
            f"{ticker} traded at {pe:.2f}× trailing earnings{when}, above the peer median of {median:.2f}×. "
            f"If the multiple fell to that median with earnings unchanged, the share price would fall "
            f"by {(1 - median / pe):.1%}. This scenario assumes comparable peers and is not a forecast.")
        offsets.append("Earnings growth could offset a lower valuation multiple.")
        monitors.append("Watch for slowing earnings growth while the P/E premium persists.")
        ids.append(row["id"])
        break
    if not ids:
        return {"finding": "There is no cited risk assessment. A cash flow scenario needs operating cash "
                "flow and capital spending. A valuation downside scenario needs a verified peer premium.",
                "evidence_ids": []}
    return {"view": "Illustrative downside scenarios based on available figures",
            "finding": "\n\n".join(findings), "counterpoint": " ".join(offsets),
            "monitor": " ".join(monitors), "evidence_ids": ids}
