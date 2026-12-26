# Stock research agent

Enter one stock ticker, such as MSFT or IBM, and choose **Start research**. The app uses today's date and the latest annual financials it can retrieve. For five minutes, repeating a ticker in the same browser session reopens its pending, non-partial draft. **Refresh live data** always runs a new search. Review the sources, then save, revise or discard the draft. **Approved reports** contains earlier versions and JSON downloads.

## Run locally

From the project folder on macOS, use Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp -n .env.example .env
```

Fill in the connection settings below, then launch the app.

```bash
python -m streamlit run app.py
```

## Report generation speed

Fresh searches normally use five concurrent specialist requests followed by a separate review request to the configured OpenRouter model. This can increase latency and input-token costs. Each part can retry once after a transient error or malformed response. Set `PARALLEL_DRAFTING=false` in `.env` and restart to group the five roles in one request followed by review. Human revisions repeat the analysis and review using the original sources and revision notes.

## Connections

- Set `OPENROUTER_API_KEY` and `OPENROUTER_CHAT_MODEL` for report generation. Use a model that supports tool calls. Embedding and model requests may use credits. Retrieved excerpts are sent to the configured model.
- Set `WEEK2_DIR` to the absolute path of the Week 2 PDF retrieval project containing `query.py` and `ingest.py`. Set `WEEK2_PYTHON` to its virtual environment's Python executable. The project must have its dependencies installed.
- Set `PINECONE_API_KEY`, `PINECONE_INDEX` and `PINECONE_NAMESPACE` to match the indexed reports. The Week 2 bridge can also load credentials from that project's .env. Each report needs ticker metadata. Index new PDFs with Week 2's ingest.py.
- The bridge searches Pinecone across fiscal years for that ticker. When a populated local BM25 database is present, it uses hybrid retrieval with a temporary database copy. Otherwise it uses dense retrieval. The default local path is `WEEK2_DIR/.bm25.sqlite3`. Override it with `BM25_DB_PATH`.
- Optionally add `source_manifest.json` to the Week 2 folder, mapping document IDs to objects with `url` and `published` (YYYY-MM-DD). Unknown publication dates are flagged. Documents dated after the research date are excluded.
- Yahoo Finance supplies daily prices and annual financial snapshots. Yahoo annual period labels may differ from issuer reporting dates. Set `SEC_USER_AGENT` to an app name and contact email to use SEC annual 10-K facts instead of Yahoo statements. No email is needed for Yahoo.
- Industry context includes a dated local catalog at `data/industry.json` or `INDUSTRY_FILE`.
- Optional web research uses `TAVILY_API_KEY`. Set this in .env and restart Streamlit. The [Tavily Search API](https://docs.tavily.com/documentation/api-reference/endpoint/search) receives the ticker, public industry label where available, and fixed search terms. The tool searches for business and management updates (180 days), industry developments (365 days) and recent risks (90 days). Each run makes up to three basic searches, plus one retry per transient failure. Searches may use credits. Missing credentials disable this tool only.

The agent keeps up to three distinct excerpts per search. Dates and relevance are provider-dependent. Check original links in Sources. Undated pages are marked as background. Web excerpts enter the model context and local session, and are included in approved reports and their JSON exports. Tavily excerpts are not written to Pinecone or treated as verified filings.

If OpenRouter embeddings fail, the bridge can use the local BM25 index to rank matching chunk IDs and fetch their text directly from Pinecone. This fallback requires matching IDs in both stores. A 401 from OpenRouter requires a valid OPENROUTER_API_KEY for semantic search, web embeddings and generated summaries. Check for duplicate settings in .env.

Keep credentials in local environment variables or .env. Restart Streamlit after changing settings.

## Reading the research note

The first section gives a research recommendation, bull and bear cases, and a condition to monitor. Business quality, industry positioning, financials, relative valuation and downside risks follow. These are model interpretations. Check each section against the numbered source list. A company profile can describe a business even when there is no indexed filing.

Yahoo annual history is limited to the years returned, with cash flow after capital expenditure and net margins calculated for matching dates. Revenue and diluted EPS compound growth use positive endpoints spanning approximately two years or more. A low starting EPS can inflate growth.

### Analyst responsibilities and review

- Business assesses customer economics, moat durability, management execution and capital allocation.
- Financial compares historical trends, margins, earnings quality and cash conversion.
- Industry checks market trends, competitor positioning and growth opportunities.
- Valuation weighs peer multiples, discounted cash flows and margin of safety.
- Risk tests the thesis against company-specific downside scenarios and warning indicators.
- The reviewer reads all five assessments and the supplied excerpts, challenges the central assumption, checks citations and consolidates a research stance. The report shows each verdict and reason. Unsupported assessments and unlinked checks defer the recommendation. The same model performs the review, so verify material claims against primary documents before relying on them. The existing source freshness checks still apply.

### Illustrative equity valuation

The equity DCF uses annual operating cash flow less absolute capital spending as a proxy for cash available to equity. It assumes zero net borrowing, no preferred distributions and constant shares. These simplifying assumptions can be unreliable for leveraged firms and volatile cash flows. The approach follows the [equity cash flow framework](https://pages.stern.nyu.edu/~adamodar/pdfiles/eqnotes/dcfall.pdf) with fixed sensitivity inputs chosen for this app.

| Scenario | Annual growth for five years | Equity discount rate | Perpetual growth |
| --- | ---: | ---: | ---: |
| Bear | −2% | 12% | 1% |
| Base | 4% | 10% | 2% |
| Bull | 8% | 9% | 2.5% |

Discount each of the five projected annual cash flows and the terminal value to present value. Terminal value is year-six cash flow divided by the discount rate less perpetual growth. Divide equity value by current outstanding shares. Margin of safety is (scenario value per share − raw closing price) / scenario value per share. The table shows how much of the result depends on terminal value. Rates are illustrative assumptions, not company forecasts. The app explains exclusions such as nonpositive cash flow, financial services, real estate, missing shares, inconsistent currencies or stale prices. It currently supports USD scenarios only.

The agent checks up to five other leading companies in Yahoo's industry group. It reports medians only with at least two valid observations per measure. Trailing P/E excludes nonpositive values. Quarterly revenue growth is year over year and reporting periods can differ. The sample does not measure the whole market.

For companies with a positive trailing multiple and comparable peers, the sensitivity table assumes annual EPS growth of 0%, 10% or 20%. It compares an unchanged multiple with an exit at the current peer median. Required annual EPS growth for 10% annual price growth is `1.10 × (company P/E ÷ peer median P/E)^(1/3) − 1`. This three-year illustration excludes dividends and fees. It is neither a forecast nor a price target.

## Automatic Pinecone storage

Each fresh ticker search refreshes public financials and prices. Before generating the report, the app writes the available snapshots to `PINECONE_WEB_NAMESPACE` (default `web-evidence`) in the existing index. Use a dedicated namespace separate from `PINECONE_NAMESPACE`. The agent uses Week 2's embedding model for searchable summaries. This can consume OpenRouter credits.

- `web:MSFT:financials` holds the latest annual figures. `web:MSFT:prices` holds daily adjusted closes, dates, the latest raw close and available split dates. Replace MSFT with the requested ticker.
- Metadata includes the source URL, period end, retrieval timestamp, content fingerprint and a `data_json` string for the numeric payload. The retrieval timestamp reflects when the stored version was collected.
- The bridge fetches existing IDs and skips unchanged content and older periods. A changed snapshot replaces the corresponding record. Missing data leaves the previous record untouched.
- The UI and log show the sync status. A failed write does not block report review. Run another search to retry. Report approval or rejection does not change the underlying evidence.
- Company PDFs stay in the original namespace. Drafts, review notes, synthetic fixtures and generated reports are excluded from web ingestion. Search still retrieves fresh data from providers and does not use a stored snapshot to fill a failed web request.

## Workflow

The LangGraph agent runs the Pinecone lookup, financial statement retrieval, price history and local calculations before requesting a draft. A missing source does not stop the other searches. The model can request additional evidence and must cite returned evidence IDs. Python checks citations and freshness. Check **Research activity** for errors or empty results. If the model fails, the app can still show a partial report with available excerpts.

[stock_agent/tools.py](stock_agent/tools.py) defines the LangChain tools with `@tool` and Pydantic arguments. [stock_agent/graph.py](stock_agent/graph.py) controls tool selection, retries, evidence validation, checkpointing and human review. The graph provides trusted inputs via `RunnableConfig`. SQLite stores sessions and approved reports in `data/local/`. Only approval of the current draft publishes a version.

## Diagnostics and tests

```bash
tail -n 50 -f data/local/agent.log
python -m pytest -q
```

The log rotates at 5 MB with three backups. Keep logs private as they contain tickers, session IDs and review decisions. Tests use isolated data, mock services and offline fixtures. They do not require paid inference.
