"""Streamlit entry point for ticker-only research."""
import json
import re
from time import monotonic
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from stock_agent import tavily_search
from stock_agent.drafting import ROLES
from stock_agent.financial_display import financial_finding, financial_rows, history_rows, metric_rows, unpack
from stock_agent.graph import build_graph, ticker_research
from stock_agent.repository import reports, sources
from stock_agent.run_logging import configure

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
LOCAL = ROOT / "data" / "local"
LOCAL.mkdir(parents=True, exist_ok=True)
DB = LOCAL / "research.sqlite3"
CP = LOCAL / "checkpoints.sqlite3"

st.set_page_config(page_title="Stock Research", page_icon="📊")
try:
    configure(LOCAL / "agent.log")
except OSError:
    st.warning("Cannot write data/local/agent.log. Check folder permissions.")


def graph_call(thread, action=None, resume=False, progress=None):
    config = {"configurable": {"thread_id": thread}, "recursion_limit": 70}
    with SqliteSaver.from_conn_string(str(CP)) as saver:
        graph = build_graph(saver, str(DB))
        if progress is not None:
            for message in graph.stream(action, config, stream_mode="custom"):
                progress(message)
        elif action is not None or resume:
            graph.invoke(action, config)
        return graph.get_state(config)


def show_valuation(row, sources):
    values = unpack(row["excerpt"])
    st.markdown("**Discounted cash flow and margin of safety**")
    if not values.get("scenarios"):
        st.caption(values.get("reason") or "No matching cash flow data.")
        return
    st.caption(f"Annual free cash flow through {values['period_end']} · USD {values['free_cash_flow']:,.0f} · "
               f"{values['shares']:,.0f} shares · Close on {values['price_date']} · USD {values['close']:,.2f}")
    st.dataframe([{"Scenario": case["case"], "Value per share (USD)": f"{case['value_per_share']:,.2f}",
                   "Margin of safety": f"{case['margin_of_safety_pct']:+.1f}%",
                   "5-year growth": f"{case['growth_pct']:g}%", "Discount rate": f"{case['discount_pct']:g}%",
                   "Terminal growth": f"{case['terminal_growth_pct']:g}%",
                   "Terminal share of value": f"{case['terminal_share_pct']:.1f}%"}
                  for case in values["scenarios"]], hide_index=True)
    st.caption(values["method"])
    st.caption("Margin of safety = (scenario value − closing price) ÷ scenario value. "
               "Negative values mean the price exceeds the scenario value. These are sensitivity tests, not price targets.")
    st.caption("Inputs · " + ", ".join(sources[i] for i in row["input_ids"] if i in sources))


def display_report(draft, evidence):
    st.subheader(f"{draft['ticker']} research report")
    year = draft.get("fiscal_year")
    st.caption(f"As of {draft['as_of']} · For research only")
    years = {str(row.get("fiscal_year")).removesuffix(".0") for row in evidence
             if row["kind"] == "company_report"}
    indexed_years = sorted(y for y in years if len(y) == 4 and y.isdigit())
    price_date = max((row.get("period_end") or "" for row in evidence if row["kind"] == "prices"), default="")
    periods = []
    if indexed_years:
        periods.append("Indexed reports " + ", ".join("FY" + y for y in indexed_years))
    if year and any(row["kind"] == "financials" for row in evidence):
        periods.append(f"Financials FY{year}")
    if price_date:
        periods.append(f"Prices through {price_date}")
    if periods:
        st.caption(" · ".join(periods))
    if draft.get("mode") != "live":
        st.info("Archived demonstration. Prices may be synthetic.")
    if draft.get("partial"):
        st.warning("Partial report. " + (draft.get("gaps") or ["The analysis is incomplete."])[0])
    labels = {"thesis": "Research recommendation", "business": "Business quality",
              "industry": "Industry and competitors", "financials": "Earnings and cash flow",
              "valuation_technical": "Stock valuation", "risks": "Downside risks"}
    sources_by_id = {row["id"]: f"S{i}" for i, row in enumerate(evidence, 1)}
    comparison = next((json.loads(e["excerpt"]) for e in evidence if e["kind"] == "peer_comparison"), None)
    review = draft.get("research_review")
    dcf = next((e for e in evidence if e["kind"] == "dcf"), None)
    for key, label in labels.items():
        section = draft["sections"][key]
        st.markdown(f"#### {label}")
        if review and key == "thesis":
            st.caption("Research reviewer · " + draft["suitability"])
            st.write("**Key assumption challenged**", review["challenge"])
            with st.expander("Evidence review by analyst"):
                for name, check in review["checks"].items():
                    refs = ", ".join(sources_by_id[i] for i in check["evidence_ids"] if i in sources_by_id)
                    st.markdown(f"**{ROLES[name][0]} · {check['verdict'].capitalize()}**")
                    st.write(check["reason"])
                    st.caption(refs or "No matching source")
                st.caption("The reviewer checks the supplied excerpts using the same model. Verify important claims against original sources.")
        elif review:
            st.caption(ROLES[key][0] + " · " + review["checks"][key]["verdict"].capitalize())
        if section.get("view"):
            st.markdown("**" + section["view"] + "**")
        if key == "financials":
            finding, facts = financial_finding(section, evidence)
            st.markdown(finding.replace("$", r"\$"))
            rows = financial_rows(facts)
            if rows:
                st.caption(f"Year ended {facts.get('period_end') or 'date unavailable'} · "
                           f"{facts.get('currency') or 'Currency unavailable'} · B = billion, M = million")
                st.dataframe(rows, hide_index=True)
        else:
            st.write(section["finding"])
        if section.get("counterpoint"):
            heading = "Bull and bear cases" if key == "thesis" else "Counterpoint"
            st.markdown(f"**{heading}** · {section['counterpoint']}")
        if section.get("monitor"):
            st.markdown("**What to watch** · " + section["monitor"])
        if key == "thesis" and not review and comparison and "pe_premium_pct" in comparison:
            st.caption("Relative stance based on peer multiples, sales growth and profitability. Monitoring thresholds are analyst judgments, not company guidance.")
        refs = [sources_by_id.get(i, i) for i in section["evidence_ids"]]
        st.caption("Sources: " + ", ".join(refs) if refs else "No cited source")
        if key == "industry" and comparison and comparison.get("peers"):
            sample = [comparison["company"], *comparison["peers"]]
            st.dataframe([{"Ticker": r["ticker"], "Trailing P/E": r["trailing_pe"],
                           "Quarterly sales growth YoY (%)": r["quarter_revenue_growth_pct_yoy"],
                           "Profit margin (%)": r["profit_margin_pct"], "Quote date": r["quote_date"]}
                          for r in sample if r], hide_index=True)
            st.caption(comparison["scope"])
        if key == "valuation_technical" and dcf:
            show_valuation(dcf, sources_by_id)
        if key == "valuation_technical" and comparison and "pe_premium_pct" in comparison:
            a,b,c = st.columns(3)
            a.metric("Trailing P/E", f"{comparison['company']['trailing_pe']:.1f}×")
            b.metric("Peer median P/E", f"{comparison['peer_median_trailing_pe']:.1f}×")
            c.metric("Premium / discount", f"{comparison['pe_premium_pct']:+.1f}%")
            hurdle = comparison["eps_cagr_for_10pct_price_growth_pct"]
            st.info(f"Required annual EPS growth: {hurdle:.1f}%. " + comparison["assumptions"])
            if comparison.get("sensitivity"):
                st.caption("Illustrative annual share price change over three years at two exit multiples. Dividends excluded.")
                st.table(comparison["sensitivity"])
    gaps = draft.get("gaps", [])
    if draft.get("partial"):
        gaps = gaps[1:]
    if gaps:
        st.warning("\n".join(f"- {gap}" for gap in gaps))
    with st.expander("Financial metrics and assessment"):
        st.write("Risk classification", draft["risk_class"])
        for name, assessment in draft.get("scorecard", {}).items():
            st.write(name.replace("_", " ").title(), "·", assessment)
        if draft.get("metrics"):
            st.dataframe(metric_rows(draft["metrics"]), hide_index=True)
    with st.expander(f"Sources ({len(evidence)})"):
        for row in evidence:
            period = row.get("period_end") or row.get("period") or ""
            st.write(sources_by_id[row["id"]], row["kind"], row.get("source") or row.get("publisher") or "", period)
            if row.get("retrieval") == "tavily":
                st.text(row["title"])
                st.caption(f"Tavily · {row['focus']} · retrieved {row['retrieved']}")
                if not row.get("published"):
                    st.caption("Publication date unverified · background only")
            if row.get("published"):
                if row.get("release_url"):
                    st.caption(f"Annual results released {row['published']} · [Issuer release]({row['release_url']}) · SEC filing date unverified")
                else:
                    st.caption(f"Published {row['published']}")
            if row["kind"] == "financials" and unpack(row["excerpt"]):
                facts = unpack(row["excerpt"])
                st.dataframe(financial_rows(facts), hide_index=True)
                if facts.get("annual_history"):
                    st.dataframe(history_rows(facts), hide_index=True)
            elif row["kind"] == "metrics" and unpack(row["excerpt"]):
                st.dataframe(metric_rows(unpack(row["excerpt"])), hide_index=True)
            elif row["kind"] == "dcf":
                st.caption("Calculated from the annual statement, share count and closing price. See Stock valuation for assumptions.")
            elif row["kind"] == "peer_comparison":
                for point in [comparison["company"], *comparison["peers"]]:
                    if point:
                        st.markdown(f"[{point['ticker']} statistics]({point['url']})")
            else:
                st.text(row["excerpt"])
            if str(row.get("url", "")).startswith(("https://", "http://")):
                st.link_button("Open source", row["url"])


def show_session(thread):
    snap = graph_call(thread)
    state = snap.values
    if not state:
        return
    with st.expander("Research activity"):
        st.caption(f"Session {thread}")
        st.dataframe(state.get("trace", []), hide_index=True)
    web_calls = [e for e in state["trace"] if e["event"]=="tool" and e["tool"]=="search_tavily"]
    if web_calls:
        count = sum(e.get("retrieval") == "tavily" for e in state["evidence"])
        st.caption(f"Tavily · {count} web sources retrieved")
        if web_calls[-1]["result"] == "error":
            st.warning("Tavily search stopped. " + web_calls[-1]["detail"])
    sync = state.get("web_sync", {})
    if sync.get("error") == "embedding_auth":
        st.warning("OpenRouter rejected the embedding request. New web records were not saved.")
    elif sync.get("status") in ("error", "invalid"):
        st.warning("Could not confirm the Pinecone update. Research continued with the available data.")
    elif sync.get("status") in ("ok", "partial"):
        st.caption(f"Pinecone · {sync['namespace']} · {sync['written']} updated · "
                   f"{sync['unchanged']} unchanged · {sync['older']} older snapshots skipped")
        if sync["status"] == "partial":
            st.warning("Only one web source was available to sync. The other record was left untouched.")
    if state.get("status") == "published":
        st.success("Report saved. Open the Approved reports tab to view it.")
        return
    if state.get("status") == "rejected":
        st.info("Report discarded.")
        return
    pauses = [i.value for task in snap.tasks for i in task.interrupts]
    if not pauses:
        if snap.next and st.button("Resume research"):
            graph_call(thread, resume=True)
            st.rerun()
        return
    task = pauses[0]
    if task["type"] != "review":
        st.info("Start a new ticker search to replace this earlier session.")
        return
    results = {e["tool"]: e["result"] for e in state["trace"] if e["event"] == "tool"}
    if any(e.get("retrieval") == "keyword_fetch" for e in state["evidence"]):
        st.info("Retrieved Pinecone reports by keyword because search embeddings were unavailable.")
    elif not any(e["kind"] == "company_report" for e in state["evidence"]):
        if results.get("search_company_reports") == "error":
            detail = next((e.get("detail") for e in reversed(state["trace"])
                           if e.get("tool") == "search_company_reports" and e.get("result") == "error"), "")
            st.warning(detail if detail and detail.startswith("OpenRouter rejected") else
                       "Company report lookup failed. See Research activity for details.")
        else:
            st.caption(f"No company PDF was retrieved for {state['ticker']}. "
                       "The agent continued with available sources. Financial and price snapshots are stored separately.")
    if any(e["event"] == "model_error" and e.get("http") == 401 for e in state["trace"]):
        st.error("OpenRouter rejected the API key (401). Update OPENROUTER_API_KEY in .env, restart Streamlit and start a new search.")
    elif any(e["event"] == "model_error" for e in state["trace"]):
        st.warning("Check the OpenRouter model, API key, credits and connection.")
    display_report(task["draft"], state["evidence"])
    with st.form(f"review_{thread}_{task['hash']}"):
        comments = st.text_area("Review notes (optional)")
        save, revise, discard = st.columns(3)
        approve = save.form_submit_button("Save report", type="primary")
        edit = revise.form_submit_button("Revise")
        reject = discard.form_submit_button("Discard")
    if edit and not comments.strip():
        st.warning("Describe what you would like revised.")
    elif approve or edit or reject:
        decision = "approve" if approve else "revise" if edit else "reject"
        with st.spinner("Updating report…"):
            graph_call(thread, Command(resume={"decision": decision, "comments": comments, "hash": task["hash"]}))
        st.rerun()


st.title("Stock research")
st.caption("Company reports, financial statements and market prices" +
           (" · Tavily web search enabled" if tavily_search.configured() else ""))
research_tab, approved_tab = st.tabs(["Research", "Approved reports"])

with research_tab:
    with st.form("research"):
        ticker = st.text_input("Stock ticker", placeholder="e.g. MSFT, IBM or RELIANCE.NS", max_chars=12)
        search_column, refresh_column = st.columns(2)
        start = search_column.form_submit_button("Start research", type="primary")
        refresh = refresh_column.form_submit_button("Refresh live data")

    if start or refresh:
        try:
            state = ticker_research(ticker)
        except ValueError as exc:
            st.error(str(exc))
        else:
            recent = st.session_state.setdefault("recent_drafts", {})
            key = (state["ticker"], state["as_of"])
            thread, created = recent.get(key, (None, 0))
            age = monotonic() - created
            cached = graph_call(thread).values if not refresh and thread and 0 <= age < 300 else {}
            if cached.get("status") == "review" and cached.get("draft") and not cached["draft"].get("partial"):
                st.session_state["thread"] = thread
                st.info(f"Reopened the {state['ticker']} draft from {int(age)} seconds ago. "
                        "Choose Refresh live data for a new search.")
            else:
                st.session_state["thread"] = state["run_id"]
                recent.pop(key, None)
                started = monotonic()
                stage = st.empty()
                try:
                    stage.caption("Retrieving company reports, financials, prices and peers…")
                    with st.spinner(f"Researching {state['ticker']}…", show_time=True):
                        snapshot = graph_call(state["run_id"], state, progress=stage.caption)
                    st.caption(f"Research completed in {monotonic() - started:.1f} seconds.")
                    draft = snapshot.values.get("draft")
                    if draft and not draft.get("partial"):
                        recent[key] = (state["run_id"], monotonic())
                except Exception as exc:
                    st.error(f"Research interrupted ({type(exc).__name__}). Check the activity log.")
                finally:
                    stage.empty()

    # A local draft link reopens a pending review without starting research or approving it.
    draft_id = st.query_params.get("draft", "")
    if not (start or refresh) and draft_id and st.session_state.get("opened_draft") != draft_id:
        if re.fullmatch(r"[a-f0-9]{32}", draft_id) and graph_call(draft_id).values.get("status") == "review":
            st.session_state["thread"] = draft_id
            st.session_state["opened_draft"] = draft_id
        else:
            st.info("This draft is no longer pending review.")

    if st.session_state.get("thread"):
        show_session(st.session_state["thread"])

with approved_tab:
    rows = reports(DB)
    if not rows:
        st.caption("No approved reports yet. Save a report in the Research tab to see it here.")
    else:
        choice = st.selectbox("Report", rows, format_func=lambda r: f"{r['ticker']} · {r['as_of']} · v{r['version']}")
        evidence = sources(DB, choice["report_id"])
        display_report(choice["report"], evidence)
        export = {"schema_version": 1, "report_id": choice["report_id"], "version": choice["version"],
                  "approved_at": choice["approval_time"], "report": choice["report"], "sources": evidence}
        st.download_button("Download JSON", json.dumps(export, indent=2),
                           file_name=f"{choice['ticker']}-v{choice['version']}.json")
