from threading import Barrier, Event
from langgraph.checkpoint.memory import InMemorySaver
from stock_agent import graph


def test_live_overlap_stable_sources_and_progress(tmp_path, monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    ready = Barrier(4, timeout=4)
    synced = Event()
    original = graph.invoke_tool
    state = graph.ticker_research("MSFT")
    kinds = {"search_company_reports": "company_report", "get_financials": "financials",
             "get_price_history": "prices", "get_market_context": "profile"}

    def invoke(name, args, context):
        if name not in kinds:
            return original(name, args, context)
        ready.wait()
        if name == "search_company_reports":
            assert synced.wait(4)
        payload = {"get_financials": {"fiscal_year": 2025, "revenue": 100},
                   "get_price_history": {"dates": [], "adjusted_close": []}}.get(name)
        return [graph.data.evidence(kinds[name], "MSFT", name)], payload

    def sync(snapshot):
        assert [e["kind"] for e in snapshot["evidence"]] == ["financials", "prices"]
        assert snapshot["financials"]["revenue"] == 100
        synced.set()
        return {"status": "ok", "written": 2}

    monkeypatch.setattr(graph, "invoke_tool", invoke)
    monkeypatch.setattr(graph.web_store, "sync", sync)
    agent = graph.build_graph(InMemorySaver(), tmp_path / "research.db", model=graph.fixture_model)
    config = {"configurable": {"thread_id": state["run_id"]}}
    stages = list(agent.stream(state, config, stream_mode="custom"))
    result = agent.get_state(config).values
    assert synced.is_set() and result["web_sync"]["written"] == 2
    assert [e["kind"] for e in result["evidence"][:4]] == list(kinds.values())
    assert [e["step"] for e in result["trace"]] == list(range(1, len(result["trace"]) + 1))
    for i in range(2, 10, 2):
        request, response = result["messages"][i:i+2]
        assert request.tool_calls[0]["id"] == response.tool_call_id
    assert stages[0].startswith("Calculating") and stages[-1].startswith("Writing")
    assert result["status"] == "review"


def test_parallel_draft_keeps_all_sections_and_checks_citations(monkeypatch):
    from types import SimpleNamespace
    from langchain_core.messages import AIMessage
    from stock_agent import drafting
    from stock_agent.tools import TOOLS, SECTIONS
    import pytest

    state = graph.ticker_research("MSFT")
    state["trace"] = [{"event": "tool", "tool": name} for name in TOOLS if name != "submit_report"]
    state["evidence"] = [graph.data.evidence("company_report", "MSFT", "Annual statements")]
    args = graph.fixture_model(state).tool_calls[0]["args"]
    for section in args["sections"].values():
        section["evidence_ids"] = ["S1"]
    barrier = Barrier(5, timeout=3)
    finished = set()
    reviews = []
    args["checks"] = {key: {"verdict": "supported", "reason": "Matches cited data", "evidence_ids": ["S1"]}
                      for key in drafting.ROLES}
    args["challenge"] = "Growth may slow."


    class Model:
        def bind_tools(self, schemas, tool_choice, **kwargs):
            schema, = schemas
            def invoke(messages):
                assert 'S1' in messages[-1].content
                if schema is drafting.ResearchReviewer:
                    assert finished == set(drafting.ROLES)
                    assert "Analyst findings" in messages[-1].content
                    reviews.append(messages[-1].content)
                elif schema is not drafting.JointAnalysis:
                    barrier.wait()
                    finished.update(schema.model_fields)

                fields = {**args, **args["sections"]}
                part = {k: fields[k] for k in schema.model_fields}
                return AIMessage(content="", tool_calls=[dict(id="test", name=tool_choice, args=part)])
            return SimpleNamespace(invoke=invoke)

    monkeypatch.setenv("PARALLEL_DRAFTING", "true")
    provider = graph.Provider.__new__(graph.Provider)
    provider.model = Model()
    response = provider(state)
    assert len(reviews) == 1
    call, = response.tool_calls
    report = graph.invoke_tool(call["name"], call["args"], {})
    result = graph.validate(state, report, research_review=response.response_metadata["research_review"])
    assert result["research_review"]["challenge"] == "Growth may slow."
    assert set(result["sections"]) == set(SECTIONS)
    assert all(s["evidence_ids"] == [state["evidence"][0]["id"]] for s in result["sections"].values())
    report["sections"]["risks"]["evidence_ids"] = ["S9"]
    with pytest.raises(graph.ReportValidationError):
        graph.validate(state, report)
    state["requested_revision"] = "Compare operating cash flow"
    state["trace"].append({"event": "human_review"})
    provider(state)
    assert state["requested_revision"] in reviews[-1]
    monkeypatch.setenv("PARALLEL_DRAFTING", "false")
    args["checks"]["business"]["evidence_ids"] = ["S99"]
    response = provider(state)
    assert len(reviews) == 3
    assert response.response_metadata["research_review"]["checks"]["business"]["verdict"] == "unsupported"
    call, = response.tool_calls
    assert call["args"]["sections"]["business"]["evidence_ids"] == []
    assert call["args"]["sections"]["thesis"]["evidence_ids"] == []
    assert call["args"]["suitability"] == "Insufficient evidence"
