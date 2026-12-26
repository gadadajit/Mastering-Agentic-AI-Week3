from unittest.mock import Mock

import pytest

from stock_agent import graph, tavily_search
from stock_agent.data_sources import DataError, TemporaryDataError
from stock_agent.tools import invoke_tool


def test_search_filter_and_source_metadata(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "local-test-key")
    item = {"title":"Results","content":"Company results", "url":"https://issuer.example/release",
            "published_date":"Tue, 11 Mar 2025 17:00:00 GMT"}
    response = Mock(status_code=200)
    response.json.return_value = {"results":[
        item, dict(item, url=item["url"]+"#intro"), dict(item, url="https://example.org/copy"),
        dict(item, url="https://example.org/future", published_date="2026-01-01"),
        dict(item, url="https://example.org/old", published_date="2021-03-01"),
        dict(item, url="javascript:bad"), dict(item, url="https://example.org/seen"),
        dict(item, url="https://example.org/profile", title="Profile", published_date=None)]}
    post = Mock(return_value=response)
    monkeypatch.setattr(tavily_search.requests, "post", post)
    ctx = {"ticker":"IBM", "as_of":"2025-03-20", "live":True, "demo":False,
           "seen_urls":["https://example.org/seen"],"industry":"IT Services"}
    rows,_ = invoke_tool("search_tavily", {"focus":"industry"}, ctx)
    assert len(rows)==2 and rows[0]["published"]=="2025-03-11"
    assert rows[1]["publication_unverified"] and rows[0]["source"]=="issuer.example"
    assert "local-test-key" not in str(rows)
    assert post.call_args.kwargs["json"]["query"].startswith("IBM IT Services")
    assert post.call_args.kwargs["headers"]["Authorization"]=="Bearer local-test-key"
    with pytest.raises(DataError):
        invoke_tool("search_tavily", {"focus":"business"},dict(ctx,demo=True))
    assert post.call_count == 1


@pytest.mark.parametrize("status,expected", [(401,DataError),(429,TemporaryDataError),(503,TemporaryDataError)])
def test_safe_tavily_errors(monkeypatch,status,expected):
    monkeypatch.setenv("TAVILY_API_KEY","private-key")
    monkeypatch.setattr(tavily_search.requests,"post",Mock(return_value=Mock(status_code=status,text="secret")))
    with pytest.raises(expected) as err:
        tavily_search.search("TSLA","2025-12-01","risks")
    assert "secret" not in str(err.value) and "private-key" not in str(err.value)


def test_bounded_search_and_disabled_mode(monkeypatch):
    state=graph.ticker_research("IBM")
    monkeypatch.delenv("TAVILY_API_KEY",raising=False)
    assert graph.next_web_focus(state) is None
    monkeypatch.setenv("TAVILY_API_KEY","test")
    for focus in ("business","industry","risks"):
        assert graph.next_web_focus(state)==focus
        state["trace"]=graph.step(state,"tool",tool="search_tavily",result="ok",focus=focus)
    assert graph.next_web_focus(state) is None
    state["trace"]=[dict(state["trace"][0],result="error")]
    assert graph.next_web_focus(state) is None
