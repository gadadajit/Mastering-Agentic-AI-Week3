"""Public research adapters. Demo mode never calls external services."""
import json, os, sqlite3, subprocess, sys, tempfile, hashlib
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import pandas as pd
import requests
from .historical import lookup

ROOT=Path(__file__).resolve().parents[1]
class DataError(Exception): pass
class TemporaryDataError(DataError): pass

def evidence(kind, ticker, excerpt, **details):
    record={"kind":kind,"ticker":ticker,"excerpt":excerpt,**details}
    identity=json.dumps(record,sort_keys=True,default=str)
    return {"id":"E-"+hashlib.sha256(identity.encode()).hexdigest()[:12],**record}

def _get(url,headers):
    try:
        r=requests.get(url,headers=headers,timeout=20)
        if r.status_code==429 or r.status_code>=500: raise TemporaryDataError("SEC temporary response")
        r.raise_for_status()
        return r.json()
    except (requests.Timeout, requests.ConnectionError) as exc: raise TemporaryDataError("SEC network unavailable") from exc
    except requests.RequestException as exc: raise DataError("SEC request rejected") from exc

def release_match(ticker, period_end, as_of, *, document_id=None, facts=None):
    """An issuer release date applies only to the matching document or annual figures."""
    for item in json.loads((ROOT / "data/releases.json").read_text()):
        if item["ticker"] != ticker or item["period_end"] != period_end or item["published"] > as_of:
            continue
        figures = item.get("figures")
        if document_id and document_id == item.get("document_id"):
            return item
        if facts and figures and all(facts.get(k) == value for k, value in figures.items()):
            return item
    return None


def report_chunks(ticker,year,question,demo,as_of):
    if demo:
        company = lookup(ticker, year, as_of)
        if not company:
            return [], None
        e = evidence("company_report", ticker, company["summary"], period_end=company["end"],
                     published=company["published"], url=company["url"], simulation=True)
        return [e],None
    root=Path(os.getenv("WEEK2_DIR","") or ROOT/"../week2").expanduser().resolve()
    db=Path(os.getenv("BM25_DB_PATH","") or root/".bm25.sqlite3").expanduser().resolve()
    if not (root/"query.py").is_file():
        raise DataError("Set WEEK2_DIR to the folder containing query.py.")
    index=os.getenv("PINECONE_INDEX","company-reports"); ns=os.getenv("PINECONE_NAMESPACE","reports")
    # A local keyword index is optional. Pinecone can still serve dense retrieval.
    hybrid = False
    if db.is_file():
        try:
            with sqlite3.connect(db.as_uri()+"?mode=ro",uri=True) as c:
                hybrid = bool(c.execute("SELECT 1 FROM chunks WHERE index_name=? AND namespace=? LIMIT 1",
                                        (index, ns)).fetchone())
        except sqlite3.Error:
            hybrid = False
    env=os.environ.copy()
    args={"ticker":ticker,"year":year,"question":question,"index":index,"namespace":ns,"db":str(db) if hybrid else None,"as_of":as_of}
    executable=str(Path(os.getenv("WEEK2_PYTHON") or sys.executable).expanduser())
    try:
        p=subprocess.run([executable,str(ROOT/"stock_agent/week2_bridge.py"),str(root)],input=json.dumps(args),text=True,capture_output=True,timeout=90,env=env)
    except subprocess.TimeoutExpired as exc: raise TemporaryDataError("Week 2 retrieval timed out.") from exc
    if p.returncode == 41: raise DataError("OpenRouter rejected the embedding key (HTTP 401).")
    if p.returncode: raise DataError("Week 2 retrieval failed; check dependencies, credentials, index and namespace.")
    try: rows=json.loads(p.stdout)
    except ValueError as exc: raise DataError("Week 2 returned invalid JSON.") from exc
    for row in rows:
        if not row.get("published"):
            match = release_match(ticker, row.get("period_end"), as_of, document_id=row.get("document_id"))
            if match:
                row.update(published=match["published"], url=match["url"], publication_unverified=False)
    return [evidence("company_report",ticker,r.pop("excerpt"),**r) for r in rows],None

def yahoo_financials(ticker, year, as_of):
    """Current annual snapshot only. Yahoo period labels are not filing dates."""
    import math
    import yfinance as yf

    if as_of != date.today().isoformat():
        raise DataError("Yahoo Finance cannot verify historical publication dates. Use today's as-of date or configure SEC_USER_AGENT.")
    stock = yf.Ticker(ticker)
    try:
        income = stock.get_income_stmt(freq="yearly")
    except Exception as exc:
        raise TemporaryDataError("Yahoo Finance income statement unavailable.") from exc
    if income.empty:
        raise TemporaryDataError("Yahoo Finance returned an empty income statement.")
    if year is None:
        if "TotalRevenue" not in income.index:
            raise DataError("No annual revenue in Yahoo Finance statements.")
        year = max((p.year for p in income.columns if str(p.date()) <= as_of
                    and pd.notna(income.at["TotalRevenue", p])), default=None)
        if year is None:
            raise DataError("No annual revenue available by the research date.")
    periods = [p for p in income.columns if p.year == year and str(p.date()) <= as_of]
    if len(periods) != 1:
        raise DataError(f"Yahoo Finance has no unique annual period ending in {year}.")
    end = periods[0]
    prior = [p for p in income.columns if 330 <= (end - p).days <= 400]

    def value(frame, label, period=end):
        if label not in frame.index or period not in frame.columns:
            return None
        number = pd.to_numeric(frame.at[label, period], errors="coerce")
        return float(number) if pd.notna(number) and math.isfinite(number) else None

    def optional_statement(fetch):
        try:
            return fetch(freq="yearly")
        except Exception:
            return pd.DataFrame()

    balance = optional_statement(stock.get_balance_sheet)
    flows = optional_statement(stock.get_cash_flow)
    try:
        currency = stock.get_info().get("financialCurrency") or "unknown"
    except Exception:
        currency = "unknown"
    capex = value(flows, "CapitalExpenditure")
    facts = {
        "source": "Yahoo Finance", "currency": currency, "fiscal_year": year,
        "period_end": str(end.date()), "filed": None, "publication_unverified": True,
        "revenue": value(income, "TotalRevenue"),
        "previous_revenue": value(income, "TotalRevenue", prior[0]) if len(prior) == 1 else None,
        "net_income": value(income, "NetIncome"), "diluted_eps": value(income, "DilutedEPS"),
        "cash": value(balance, "CashAndCashEquivalents"),
        "long_term_debt": value(balance, "LongTermDebt"),
        "operating_cash_flow": value(flows, "OperatingCashFlow"),
        "capex": abs(capex) if capex is not None else None,
    }
    facts["annual_history"] = []
    for period in sorted(income.columns):
        revenue = value(income, "TotalRevenue", period)
        if period > end or revenue is None or revenue <= 0:
            continue
        net = value(income, "NetIncome", period)
        cash = value(flows, "OperatingCashFlow", period)
        investment = value(flows, "CapitalExpenditure", period)
        free_cash = cash - abs(investment) if cash is not None and investment is not None else None
        facts["annual_history"].append({
            "period_end": str(period.date()), "revenue": revenue,
            "diluted_eps": value(income, "DilutedEPS", period),
            "net_margin_pct": round(100 * net/revenue, 2) if net is not None else None,
            "free_cash_flow": free_cash,
            "free_cash_flow_margin_pct": round(100 * free_cash/revenue, 2) if free_cash is not None else None,
        })
    if facts["revenue"] is None:
        raise DataError(f"Yahoo Finance has no annual revenue for {year}.")
    match = release_match(ticker, facts["period_end"], as_of, facts=facts)
    if match:
        facts.update(publication_unverified=False, released=match["published"], release_url=match["url"])
    row = evidence("financials", ticker, "Yahoo Finance annual snapshot. Filing date unverified. " + json.dumps(facts),
                   url=f"https://finance.yahoo.com/quote/{ticker}/financials/",
                   period_end=facts["period_end"], publication_unverified=not match,
                   published=facts.get("released"), release_url=facts.get("release_url"),
                   source="Yahoo Finance", retrieved=datetime.now(timezone.utc).isoformat())
    return [row], facts

def financial_data(ticker,year,demo,as_of):
    if demo:
        company = lookup(ticker, year, as_of)
        if not company:
            return [], None
        f = dict(revenue=company["revenue"], previous_revenue=company["prior"],
                 diluted_eps=company["eps"], currency="USD", period_end=company["end"], fiscal_year=year)
        summary = (f"FY{year} ended {company['end']}. Revenue USD {f['revenue']:,}, "
                   f"prior year USD {f['previous_revenue']:,}, diluted EPS USD {f['diluted_eps']:.2f}.")
        e = evidence("financials", ticker, summary, url=company.get("financial_url", company["url"]),
                     period_end=company["end"], published=company["published"], simulation=True)
        return [e],f
    agent=os.getenv("SEC_USER_AGENT", "").strip()
    if not agent:
        return yahoo_financials(ticker,year,as_of)
    if "@" not in agent: raise DataError("Correct SEC_USER_AGENT or leave it blank for Yahoo Finance.")
    headers={"User-Agent":agent,"Accept-Encoding":"gzip, deflate"}
    tickers=_get("https://www.sec.gov/files/company_tickers.json",headers)
    match=next((v for v in tickers.values() if v["ticker"]==ticker),None)
    if not match: return [],None
    cik=str(match["cik_str"]).zfill(10)
    url=f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
    facts=_get(url,headers)["facts"].get("us-gaap",{})
    def rows(tags,unit):
        result=[]
        for tag in tags:
            for x in facts.get(tag,{}).get("units",{}).get(unit,[]):
                if x.get("form")!="10-K" or x.get("fp")!="FY" or x.get("filed","9999")>as_of or not x.get("start") or not x.get("end"): continue
                if 330<=(date.fromisoformat(x["end"])-date.fromisoformat(x["start"])).days<=400:
                    result.append({**x,"tag":tag})
        return result
    rev=rows(["RevenueFromContractWithCustomerExcludingAssessedTax","Revenues","SalesRevenueNet"],"USD")
    if year is None:
        year = max((x["fy"] for x in rev if isinstance(x.get("fy"), int)), default=None)
        if year is None:
            return [], None
    selected=[x for x in rev if x.get("fy")==year]
    if not selected: return [],None
    # Original annual filing's latest period, not comparative year embedded in that filing.
    chosen=max(selected,key=lambda x:(x["end"],-date.fromisoformat(x["filed"]).toordinal()))
    end,start,accn=chosen["end"],chosen["start"],chosen["accn"]
    def exact(tags,unit):
        return next((x for x in rows(tags,unit) if x["start"]==start and x["end"]==end and x["accn"]==accn),None)
    prev=[x for x in rev if x["accn"]==accn and x["end"]<start and 0<(date.fromisoformat(start)-date.fromisoformat(x["end"])).days<=7]
    f={"currency":"USD","fiscal_year":year,"period_end":end,"filed":chosen["filed"],"revenue":chosen["val"],"previous_revenue":max(prev,key=lambda x:x["end"])["val"] if prev else None}
    tags={"diluted_eps":(["EarningsPerShareDiluted"],"USD/shares"),"net_income":(["NetIncomeLoss"],"USD"),"operating_cash_flow":(["NetCashProvidedByUsedInOperatingActivities"],"USD"),"capex":(["PaymentsToAcquirePropertyPlantAndEquipment"],"USD")}
    provenance={"revenue":chosen}
    for k,(tag,unit) in tags.items():
        x=exact(tag,unit); f[k]=x["val"] if x else None
        if x: provenance[k]=x
    for k,tag in {"cash":"CashAndCashEquivalentsAtCarryingValue","long_term_debt":"LongTermDebtNoncurrent"}.items():
        hit=next((x for x in facts.get(tag,{}).get("units",{}).get("USD",[]) if x.get("end")==end and x.get("accn")==accn and not x.get("start")),None)
        f[k]=hit["val"] if hit else None
        if hit: provenance[k]={**hit,"tag":tag}
    e=evidence("financials",ticker,json.dumps(f),url=url,period_end=end,published=chosen["filed"],accession=accn,provenance=provenance)
    return [e],f

def industry_data(ticker,industry,geography,as_of,demo):
    path=Path(os.getenv("INDUSTRY_FILE","data/industry.json"))
    if not path.is_absolute(): path=ROOT/path
    try: rows=json.loads(path.read_text())
    except (OSError,ValueError) as exc: raise DataError("Industry evidence catalog missing or invalid.") from exc
    def industry_key(label):
        key = label.strip().casefold()
        return {"semiconductors": "semiconductor", "smartphones": "smartphone",
                "cloud infrastructure services": "cloud infrastructure"}.get(key, key)
    filtered = [r for r in rows if industry_key(r["industry"]) == industry_key(industry)
                and r["geography"].strip().casefold() == geography.strip().casefold()
                and r["published"] <= as_of]
    return [evidence("industry",ticker,r["excerpt"],**{k:v for k,v in r.items() if k!="excerpt"},simulation=demo) for r in filtered],None

def price_data(ticker,as_of,demo):
    if demo:
        import math
        dates=pd.bdate_range(end=as_of,periods=252)
        base, slope = {"NVDA": (80, .15), "MSFT": (340, .35), "AAPL": (190, .08)}.get(ticker, (100, .05))
        vals=[round(base+i*slope+3*math.sin(i/9),2) for i in range(252)]
        p={"dates":[str(x.date()) for x in dates],"adjusted_close":vals,"raw_close":vals[-1],"currency":"USD","eps_basis_verified":True,"simulation":True}
        return [evidence("prices",ticker,"SYNTHETIC adjusted price series and closing price for calculation demonstration only; not market data. Synthetic split basis assumed compatible with historical FY EPS; resulting P/E is illustrative.",period_end=p["dates"][-1],simulation=True)],p
    try:
        import yfinance as yf
        end=date.fromisoformat(as_of)+timedelta(days=1)
        t=yf.Ticker(ticker)
        frame=t.history(start=end-timedelta(days=400),end=end,auto_adjust=False,actions=True,raise_errors=True)
    except Exception as exc: raise TemporaryDataError("Market data provider unavailable.") from exc
    if frame.empty or "Adj Close" not in frame: return [],None
    frame=frame.dropna(subset=["Adj Close","Close"])
    if frame.empty: return [],None
    currency=t.history_metadata.get("currency","unknown")
    p={"dates":[str(x.date()) for x in frame.index],"adjusted_close":frame["Adj Close"].tolist(),"raw_close":float(frame["Close"].iloc[-1]),"currency":currency,"eps_basis_verified":False,"simulation":False,"split_dates":[str(x.date()) for x in frame.index[frame["Stock Splits"]!=0]] if "Stock Splits" in frame else None}
    e=evidence("prices",ticker,f"{len(frame)} daily historical adjusted closes; latest raw close {p['raw_close']} {currency}. EPS split basis not verified.",url=f"https://finance.yahoo.com/quote/{ticker}/history/",period_end=p["dates"][-1],retrieved=datetime.now(timezone.utc).isoformat())
    return [e],p
