import pytest
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from pydantic import ValidationError

from stock_agent.tools import TOOLS, SECTIONS, invoke_tool


def test_bound_tool_schemas_hide_graph_context():
    model = ChatOpenAI(model="test", api_key="unused")
    assert all(isinstance(t, BaseTool) for t in TOOLS.values())
    bound = model.bind_tools(list(TOOLS.values()), parallel_tool_calls=False)
    schemas = {t["function"]["name"]: t["function"]["parameters"] for t in bound.kwargs["tools"]}
    assert {k: set(v["properties"]) for k, v in schemas.items()} == {
        "get_market_context": set(), "get_financials": set(), "get_price_history": set(), "calculate_metrics": set(),
        "ask_user": {"question"}, "search_company_reports": {"question"},
        "search_industry_data": {"industry", "geography"}, "search_tavily": {"focus"},
        "submit_report": {"sections", "scorecard", "risk_class", "suitability", "gaps"},
    }
    sections = schemas["submit_report"]["properties"]["sections"]
    assert set(sections["required"]) == set(SECTIONS)


@pytest.mark.parametrize("name,args", [
    ("get_financials", {"ticker": "OTHER"}),
    ("get_price_history", {"as_of": "2030-01-01"}),
    ("calculate_metrics", {"prices": [100]}),
    ("submit_report", {"sections": {}}),
])
def test_tool_input_validation(name, args):
    with pytest.raises(ValidationError):
        invoke_tool(name, args, {})


def test_clarification_tool():
    assert TOOLS["ask_user"].invoke({"question": "  Which horizon? "}) == "Which horizon?"


def test_empty_report_level_citations_do_not_discard_valid_sections():
    from stock_agent.graph import fixture_model, ticker_research

    state = ticker_research("IBM")
    state["trace"] = [{"event": "tool", "tool": name} for name in TOOLS]
    args = fixture_model(state).tool_calls[0]["args"]
    args["sections"]["business"]["evidence_ids"] = ["S3"]
    report = invoke_tool("submit_report", dict(args, evidence_ids=[]), {})
    assert report["sections"]["business"]["evidence_ids"] == ["S3"]
    with pytest.raises(ValidationError):
        invoke_tool("submit_report", dict(args, evidence_ids=["unscoped"]), {})


def test_nested_thesis_wins_without_importing_report_level_citations():
    from stock_agent.graph import fixture_model, ticker_research, validate, ReportValidationError

    state = ticker_research("MSFT")
    state["trace"] = [{"event": "tool", "tool": name} for name in TOOLS]
    args = fixture_model(state).tool_calls[0]["args"]
    args["sections"]["thesis"]["evidence_ids"] = ["S2"]
    args["thesis"] = dict(args["sections"]["thesis"], finding="Extra copy", evidence_ids=["S1"])
    args.update(score=0, evidence_ids=["S1"])
    context = {"report_ids": ["S1"]}
    report = invoke_tool("submit_report", args, context)
    assert report["sections"]["thesis"] == args["sections"]["thesis"]
    assert "thesis" not in report and "score" not in report
    with pytest.raises(ReportValidationError, match="Unknown evidence citation"):
        validate(state, report)
    del args["scorecard"]
    with pytest.raises(ValidationError):
        invoke_tool("submit_report", args, context)
