"""FY2025 earnings releases for the two demonstration modes."""

COMPANIES = {
    "NVDA": dict(
        name="NVIDIA", industry="semiconductor", default_date="2025-02-28",
        published="2025-02-26", end="2025-01-26", revenue=130497000000, prior=60922000000, eps=2.94,
        summary="NVIDIA develops accelerated computing platforms. Data center demand drove growth.",
        url="https://investor.nvidia.com/financial-info/financial-reports-and-sec-filings/default.aspx"),
    "MSFT": dict(
        name="Microsoft", industry="cloud infrastructure", default_date="2025-08-01",
        published="2025-07-30", end="2025-06-30", revenue=281724000000, prior=245122000000, eps=13.64,
        summary="Microsoft sells productivity software and cloud services. Azure and other cloud services contributed to growth in its Intelligent Cloud segment.",
        url="https://www.microsoft.com/en-us/Investor/earnings/fy-2025-Q4/press-release-webcast"),
    "AAPL": dict(
        name="Apple", industry="smartphone", default_date="2025-10-31",
        published="2025-10-30", end="2025-09-27", revenue=416161000000, prior=391035000000, eps=7.46,
        summary="Apple sells devices and services. Its FY2025 results included a September-quarter record for iPhone revenue.",
        url="https://www.apple.com/newsroom/2025/10/apple-reports-fourth-quarter-results/",
        financial_url="https://images.apple.com/newsroom/pdfs/fy2025-q4/FY25_Q4_Consolidated_Financial_Statements.pdf"),
}
ALIASES = {company["name"].upper(): symbol for symbol, company in COMPANIES.items()}


def lookup(ticker, year, as_of):
    company = COMPANIES.get(ticker)
    if company and year == 2025 and as_of >= company["published"]:
        return company
    return None
