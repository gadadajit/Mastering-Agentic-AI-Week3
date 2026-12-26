from types import SimpleNamespace
from unittest.mock import Mock

from langchain_core.documents import Document
from langgraph.checkpoint.memory import InMemorySaver

from stock_agent.graph import build_graph, initial
from stock_agent.week2_bridge import keyword_fetch


def test_keyword_fetch_uses_remote_content_in_local_rank_order():
    index = Mock()
    matches = [(Document(id=key, page_content="local"), score)
               for key, score in (("a", -2), ("b", -1), ("absent", 0))]
    index.fetch.return_value.vectors = {
        key: SimpleNamespace(metadata={"text": "remote " + key, "ticker": "MSFT"})
        for key in ("b", "a")
    }
    rows = keyword_fetch(index, "reports", matches)
    index.fetch.assert_called_once_with(ids=["a", "b", "absent"], namespace="reports")
    assert [(doc.page_content, score) for doc, score in rows] == [("remote a", -2), ("remote b", -1)]
    assert rows[0][0].metadata == {"ticker":"MSFT"}


def test_auth_error_is_actionable_and_not_retried(tmp_path):
    error = RuntimeError("sensitive provider details")
    error.status_code = 401
    model = Mock(side_effect=error)
    state = initial("MSFT", 2025, "2025-08-01", "general")
    agent = build_graph(InMemorySaver(), tmp_path / "research.db", model=model)
    result = agent.invoke(state, {"configurable": {"thread_id": state["run_id"]}})
    assert model.call_count == 1
    assert result["trace"][-1]["http"] == 401
    assert "OpenRouter" in result["draft"]["gaps"][0]
    assert "sensitive" not in str(result["draft"])
