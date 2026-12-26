"""Current company profiles and a bounded, reproducible peer comparison."""
from datetime import date, datetime, timezone
import json
from math import isfinite
from statistics import median

from .data_sources import evidence, TemporaryDataError


def number(value):
    if isinstance(value, (int, float)) and isfinite(value):
        return float(value)
    return None


def observation(symbol, info, as_of):
    stamp = number(info.get("regularMarketTime"))
    if not stamp:
        return None
    day = datetime.fromtimestamp(stamp, timezone.utc).date()
    if not 0 <= (as_of - day).days <= 7:
        return None
    pe = number(info.get("trailingPE"))
    growth = number(info.get("revenueGrowth"))
    margin = number(info.get("profitMargins"))
    return {
        "ticker": symbol, "quote_date": day.isoformat(),
        "trailing_pe": round(pe, 2) if pe and pe > 0 else None,
        "quarter_revenue_growth_pct_yoy": round(100 * growth, 2) if growth is not None else None,
        "profit_margin_pct": round(100 * margin, 2) if margin is not None else None,
        "url": f"https://finance.yahoo.com/quote/{symbol}/key-statistics/",
    }


def compare(subject, peers):
    result = {"company": subject, "peers": peers}
    for field in ("trailing_pe", "quarter_revenue_growth_pct_yoy", "profit_margin_pct"):
        sample = [p[field] for p in peers if p[field] is not None]
        if len(sample) >= 2:
            result["peer_median_" + field] = round(median(sample), 2)
    benchmark = result.get("peer_median_trailing_pe")
    pe = subject.get("trailing_pe") if subject else None
    if benchmark and pe:
        ratio = pe / benchmark
        result["pe_premium_pct"] = round(100 * (ratio - 1), 1)
        # Price = EPS * P/E. Solve for EPS growth at a hypothetical exit multiple.
        result["eps_cagr_for_10pct_price_growth_pct"] = round(100 * (1.10 * ratio ** (1/3) - 1), 1)
        result["sensitivity"] = [
            {"EPS growth per year": f"{growth:.0%}",
             "P/E unchanged": f"{growth:.1%}",
             "P/E at peer median": f"{(1+growth) / ratio**(1/3) - 1:.1%}"}
            for growth in (0, .10, .20)
        ]
        result["assumptions"] = ("Illustration only. 3-year horizon, 10% annual share price growth, "
                                 "exit at today's peer median trailing P/E. Excludes dividends and fees.")
    return result


def market_context(ticker, as_of):
    import yfinance as yf

    day = date.fromisoformat(as_of)
    if day != date.today():
        return [], None
    try:
        info = yf.Ticker(ticker).get_info()
    except Exception as exc:
        raise TemporaryDataError("Company profile unavailable.") from exc
    industry = info.get("industryKey")
    rows = []
    summary = info.get("longBusinessSummary")
    if summary:
        rows.append(evidence("profile", ticker, summary[:2600], source="Yahoo Finance",
                             url=f"https://finance.yahoo.com/quote/{ticker}/profile/",
                             industry=info.get("industry"), sector=info.get("sector"), retrieved=as_of,
                             shares_outstanding=number(info.get("sharesOutstanding")),
                             quote_currency=info.get("currency"), quote_type=info.get("quoteType")))
    peers = []
    if industry:
        try:
            candidates = yf.Industry(industry).top_companies.index
        except Exception:
            candidates = []
        for symbol in [x for x in candidates if x != ticker][:5]:
            try:
                other = yf.Ticker(symbol).get_info()
                if other.get("industryKey") != industry:
                    continue
                point = observation(symbol, other, day)
                if point:
                    peers.append(point)
            except Exception:
                continue
    subject = observation(ticker, info, day)
    if not subject and not peers:
        return rows, None
    comparison = compare(subject, peers)
    comparison["industry"] = info.get("industry")
    comparison["scope"] = ("Up to five other leading companies from Yahoo's industry list. "
                           "Quote dates are not accounting dates. Quarter ends can differ. "
                           "Medians exclude missing values and nonpositive P/E. This is a sample, not market growth.")
    rows.append(evidence("peer_comparison", ticker, json.dumps(comparison), source="Yahoo Finance",
                         retrieved=as_of, url=f"https://finance.yahoo.com/quote/{ticker}/key-statistics/"))
    return rows, comparison


def apply_comparison(draft, evidence):
    """Render relative judgments from the actual observations, preserving source IDs."""
    row = next((e for e in evidence if e["kind"] == "peer_comparison"), None)
    if not row or draft["mode"] != "live":
        return
    data = json.loads(row["excerpt"])
    firm = data.get("company")
    if not firm or not data.get("peers"):
        return
    ticker = draft["ticker"]
    sections = draft["sections"]
    reference = [row["id"]]
    growth = firm["quarter_revenue_growth_pct_yoy"]
    median_growth = data.get("peer_median_quarter_revenue_growth_pct_yoy")
    margin = firm["profit_margin_pct"]
    median_margin = data.get("peer_median_profit_margin_pct")
    industry = data.get("industry") or "industry"
    if growth is not None and median_growth is not None:
        gap = growth - median_growth
        direction = "ahead of" if gap > 0 else "behind"
        position = "broadly in line with" if abs(gap) < 1 else direction
        names = ", ".join(p["ticker"] for p in data["peers"] if p["quarter_revenue_growth_pct_yoy"] is not None)
        text = (f"{ticker} reported {growth:g}% quarterly revenue growth year over year. "
                f"The median among {names} was {median_growth:g}%. ")
        if margin is not None and median_margin is not None:
            text += (f"Profit margin was {margin:g}% against a peer median of {median_margin:g}%. "
                     + ("The margin advantage may support a richer multiple if it persists."
                        if margin > median_margin else "Current profitability provides no clear reason to pay a premium."))
        original = sections["industry"]
        study_ids = [e["id"] for e in evidence if e["kind"] == "industry" and e["id"] in original["evidence_ids"]]
        web_ids = [e["id"] for e in evidence if e["kind"] == "web_search" and e["id"] in original["evidence_ids"]]
        if web_ids:
            text += " " + original["finding"]
        if not study_ids:
            studies = [e for e in evidence if e["kind"] == "industry" and e.get("published")]
            if studies:
                study_ids = [max(studies, key=lambda e: e["published"])["id"]]
        if study_ids:
            study = next(e for e in evidence if e["id"] == study_ids[0])
            text += f" Historical context ({study.get('published', 'undated')}): " + study["excerpt"]
        sections["industry"] = {
            "view": f"{industry} · Growth {position} peers",
            "finding": text,
            "counterpoint": "The companies can have different sales mixes and quarter ends. This sample cannot establish market share or total industry demand.",
            "monitor": "Compare growth and profit margins again after the next release. Faster growth with falling margins may signal a costly push for volume.",
            "evidence_ids": list(dict.fromkeys(reference + study_ids + (original["evidence_ids"] if web_ids else []))),
        }
    if "pe_premium_pct" not in data:
        return
    premium = data["pe_premium_pct"]
    hurdle = data["eps_cagr_for_10pct_price_growth_pct"]
    benchmark = data["peer_median_trailing_pe"]
    multiple = firm["trailing_pe"]
    relative = "premium" if premium > 0 else "discount"
    view = f"{abs(premium):g}% {relative} to peers" if premium else "In line with peers"
    text = (f"{ticker} trades at {multiple:g}× trailing earnings versus a peer median of {benchmark:g}×. "
            f"If the multiple moves to that median over three years, EPS would need to grow {hurdle:g}% "
            "annually for the share price to rise 10% per year, excluding dividends. "
            "If the multiple holds, the same price return requires 10% EPS growth.")
    sections["valuation_technical"] = {
        "view": view, "finding": text,
        "counterpoint": ("A business with durable margin advantages may retain its premium. The peer median is a stress test, not a fair-value estimate."
                         if premium > 0 else "A lower multiple may reflect weaker growth or cyclical earnings. Repricing to the median is not guaranteed."),
        "monitor": "Track diluted EPS and cash flow together. A rising multiple without better cash generation makes the case more dependent on sentiment.",
        "evidence_ids": reference,
    }
    thesis = sections["thesis"]
    if not thesis["evidence_ids"]:
        return
    # The benchmark is relative. Distinguish the stock's price from the firm's quality.
    stance = "Watch" if premium > 0 else "Investigate the discount" if premium < 0 else "Review earnings durability"
    if premium < 0 and growth is not None and median_growth is not None and growth < median_growth - 1:
        stance = "Cautious"
    if (premium < 0 and growth is not None and median_growth is not None and growth >= median_growth
            and margin is not None and median_margin is not None and margin >= median_margin):
        stance = "Worth further research"
    if premium > 0 and growth is not None and median_growth is not None and growth < median_growth + 1:
        reason = "Recent sales growth shows little advantage over peers. Paying a premium depends on durable profitability or faster future earnings growth."
    elif stance == "Worth further research":
        reason = "Growth and profitability match or exceed the sample medians despite the lower earnings multiple. Check whether that advantage survives a full cycle."
    elif stance == "Cautious":
        reason = "Slower sales growth may explain the discount. Look for evidence of a recovery before relying on multiple expansion."
    elif premium > 0:
        reason = "The earnings premium leaves less room for disappointment. Look for cash flow growth that can sustain the valuation."
    else:
        reason = "Check whether current earnings and margins can hold through a weaker demand cycle before assuming upside."
    thesis["view"] = f"{stance} · {view}"
    thesis["finding"] = reason + " " + thesis["finding"]
    thesis["evidence_ids"] = list(dict.fromkeys(thesis["evidence_ids"] + reference))
