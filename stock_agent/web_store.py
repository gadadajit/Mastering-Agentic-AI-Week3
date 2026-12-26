"""Build Pinecone records only from live, provider-sourced financials and prices."""
from datetime import date, datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from .data_sources import ROOT


def snapshot(row, payload, as_of):
    """Keep numeric data in metadata and embed a concise searchable description."""
    kind = row["kind"]
    if kind not in ("financials", "prices") or row.get("simulation") or payload.get("simulation"):
        return None
    period = row["period_end"]
    if date.fromisoformat(period) > date.fromisoformat(as_of):
        return None
    ticker = row["ticker"]
    url = row["url"]
    if url.startswith("https://finance.yahoo.com/"):
        source = "Yahoo Finance"
    elif kind == "financials" and url.startswith("https://data.sec.gov/"):
        source = "SEC"
    else:
        return None
    if kind == "prices":
        dates, closes = payload["dates"], payload["adjusted_close"]
        if not dates or dates != sorted(set(dates)) or dates[-1] != period or len(dates) != len(closes):
            return None
        if not all(math.isfinite(x) and x > 0 for x in [*closes, payload["raw_close"]]):
            return None
        fields = ("dates", "adjusted_close", "raw_close", "currency", "split_dates", "eps_basis_verified")
        summary = f"{len(dates)} adjusted closes from {dates[0]} to {period}. Latest close {payload['raw_close']}."
    else:
        if payload["period_end"] != period or not math.isfinite(payload["revenue"]):
            return None
        fields = ("fiscal_year", "period_end", "filed", "currency", "revenue", "previous_revenue",
                  "net_income", "diluted_eps", "cash", "long_term_debt", "operating_cash_flow", "capex")
        summary = f"FY{payload['fiscal_year']} annual results. " + ", ".join(
            f"{k} {payload[k]}" for k in fields[4:] if payload.get(k) is not None)
    values = {k: payload[k] for k in fields if k in payload}
    metadata = {
        "ticker": ticker, "kind": kind, "source": source, "url": url, "period_end": period,
        "text": f"{ticker} {source} {kind} in {payload.get('currency', 'unknown')}. {summary}",
        "data_json": json.dumps(values, sort_keys=True, allow_nan=False, separators=(",", ":")),
    }
    if kind == "financials":
        metadata["fiscal_year"] = payload["fiscal_year"]
        metadata["publication_unverified"] = not bool(row.get("published"))
        if row.get("published"):
            metadata["published"] = row["published"]
    encoded = json.dumps(metadata, sort_keys=True).encode()
    if len(encoded) > 38000:
        raise ValueError("Oversized snapshot")
    metadata["fingerprint"] = hashlib.sha256(encoded).hexdigest()
    metadata["retrieved"] = row.get("retrieved") or datetime.now(timezone.utc).isoformat()
    return {"id": f"web:{ticker}:{kind}", "metadata": metadata}


def sync(state):
    if state["mode"] != "live" or not state.get("automatic"):
        return {"status": "skipped"}
    records = {}
    rejected = 0
    for row in state["evidence"]:
        kind = row["kind"]
        if kind not in ("financials", "prices") or row["ticker"] != state["ticker"]:
            continue
        try:
            record = snapshot(row, state[kind], state["as_of"])
        except (ValueError, KeyError, TypeError, OverflowError):
            record = None
        if record:
            records[kind] = record
        else:
            rejected += 1
    if not records:
        return {"status": "invalid" if rejected else "empty"}
    namespace = os.getenv("PINECONE_WEB_NAMESPACE", "web-evidence").strip()
    if not namespace or namespace == os.getenv("PINECONE_NAMESPACE", "reports").strip():
        raise ValueError("Separate web namespace required")
    root = Path(os.getenv("WEEK2_DIR") or ROOT / "../week2").expanduser().resolve()
    if not (root / "ingest.py").is_file():
        raise FileNotFoundError("Missing Week 2 ingestion module")
    args = {"operation": "sync_web", "index": os.getenv("PINECONE_INDEX", "company-reports"),
            "namespace": namespace, "records": list(records.values())}
    proc = subprocess.run([os.getenv("WEEK2_PYTHON") or sys.executable,
                           str(ROOT / "stock_agent/week2_bridge.py"), str(root)],
                          input=json.dumps(args), capture_output=True, text=True, timeout=100, check=True)
    result = json.loads(proc.stdout)
    return {"status": "partial" if rejected or len(records) < 2 else "ok",
            "namespace": namespace, **result}
