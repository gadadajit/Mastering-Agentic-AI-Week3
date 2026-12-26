import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from stock_agent import web_store
from stock_agent.week2_bridge import sync_web


def financial(period="2025-06-30", revenue=120):
    row = {"kind":"financials", "ticker":"MSFT", "period_end":period,
           "url":"https://finance.yahoo.com/quote/MSFT/financials/"}
    payload = {"period_end":period, "revenue":revenue, "fiscal_year":int(period[:4]),
               "currency":"USD", "secret":"omit"}
    return web_store.snapshot(row, payload, "2026-12-26")


def test_upsert_skips_duplicates_and_stale_records():
    idx = Mock()
    idx.fetch.return_value.vectors = {}
    idx.upsert.return_value.upserted_count = 1
    factory = Mock()
    factory.return_value.embed_documents.return_value = [[0.1, 0.2]]
    def write(record):
        return sync_web(idx, "web-evidence", [record], factory)
    record = financial()
    assert write(record)["written"] == 1
    assert idx.upsert.call_args.kwargs["namespace"] == "web-evidence"
    assert "secret" not in json.dumps(record)
    idx.fetch.return_value.vectors[record["id"]] = SimpleNamespace(metadata=record["metadata"])
    assert write(financial())["unchanged"] == 1
    assert write(financial("2024-06-30"))["older"] == 1
    assert factory.call_count == idx.upsert.call_count == 1
    assert write(financial(revenue=125))["written"] == 1
    assert idx.upsert.call_args.kwargs["vectors"][0]["id"] == record["id"]
    idx.upsert.return_value.upserted_count = 0
    with pytest.raises(RuntimeError):
        write(financial("2026-06-30"))


def test_prices_and_simulations():
    row = {"kind":"prices", "ticker":"IBM", "period_end":"2025-05-02",
           "url":"https://finance.yahoo.com/quote/IBM/history/"}
    payload = {"dates":["2025-05-01","2025-05-02"], "adjusted_close":[80,90], "raw_close":91}
    record = web_store.snapshot(row, payload, "2025-05-02")
    assert json.loads(record["metadata"]["data_json"])["adjusted_close"] == [80, 90]
    assert web_store.snapshot(row, dict(payload, simulation=True), "2025-05-02") is None
    assert web_store.snapshot(row, payload, "2025-05-01") is None
    assert web_store.snapshot(row, dict(payload, adjusted_close=[80]), "2025-05-02") is None
    assert web_store.sync({"mode":"demo", "automatic":True})["status"] == "skipped"


def test_report_namespace_protected(monkeypatch):
    monkeypatch.setenv("PINECONE_NAMESPACE","reports")
    monkeypatch.setenv("PINECONE_WEB_NAMESPACE","reports")
    state = {"mode":"live","automatic":True,"ticker":"MSFT","as_of":"2026-12-26",
             "evidence":[financial()["metadata"]], "financials":{"period_end":"2025-06-30",
             "fiscal_year":2025,"revenue":120}}
    with pytest.raises(ValueError, match="Separate"):
        web_store.sync(state)
