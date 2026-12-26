import logging
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from stock_agent import run_logging
from stock_agent.graph import build_graph, initial


def test_run_diagnostics(tmp_path, monkeypatch):
    logger = logging.Logger("test_runs")
    monkeypatch.setattr(run_logging, "logger", logger)
    path = tmp_path / "agent.log"
    run_logging.configure(path)
    run_logging.configure(path)
    state = initial("NVDA", 2025, "2025-02-28", "private-horizon", "fixture-test", True)
    config = {"configurable": {"thread_id": state["run_id"]}}
    graph = build_graph(InMemorySaver(), tmp_path / "reports.db")
    result = graph.invoke(state, config)
    review = result["__interrupt__"][0].value
    graph.invoke(Command(resume={"decision":"reject", "hash":review["hash"],
                                 "comments":"private-comment"}), config)

    def broken_model(state):
        raise RuntimeError("private-provider-secret")

    broken = build_graph(InMemorySaver(), tmp_path / "reports.db", model=broken_model)
    broken.invoke(state, config)
    logger.handlers[0].close()
    log = path.read_text()
    assert log.count("event=logging_ready") == 1
    for item in (state["run_id"], "event=tool_retry", "chunks=1", "sessions=252",
                 "event=evidence_check", "event=paused", "decision=reject",
                 "event=model_retry", "event=model_error", "error=RuntimeError", "elapsed_ms="):
        assert item in log
    assert "private-" not in log
    assert review["draft"]["sections"]["business"]["finding"] not in log
