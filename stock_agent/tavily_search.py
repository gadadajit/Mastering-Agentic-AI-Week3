"""Bounded Tavily searches for public sources. Never send report text or user notes."""
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import os
from urllib.parse import urlsplit

import requests

from .data_sources import DataError, TemporaryDataError, evidence


SEARCHES = {
    "business": ("general", 180, "investor relations latest earnings release management guidance capital allocation competitive advantage segment results"),
    "industry": ("general", 365, "industry outlook market demand competitive landscape market share research"),
    "risks": ("news", 90, "company recent developments regulatory risks competition catalysts"),
}


def configured():
    return bool(os.getenv("TAVILY_API_KEY", "").strip())


def publication_day(value):
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        try:
            stamp = parsedate_to_datetime(value)
        except (TypeError, ValueError, OverflowError):
            return None
    if stamp.tzinfo:
        stamp = stamp.astimezone(timezone.utc)
    return stamp.date()


def search(ticker, as_of, focus, industry="", seen=(), seen_titles=()):
    key = os.getenv("TAVILY_API_KEY", "").strip()
    if not key:
        raise DataError("Tavily search requires TAVILY_API_KEY.")
    topic, days, terms = SEARCHES[focus]
    end = date.fromisoformat(as_of)
    start = end - timedelta(days=days)
    context = industry[:80] if focus == "industry" else ""
    body = {
        "query": " ".join(filter(None, [ticker, context, terms])),
        "topic": topic, "search_depth": "basic", "max_results": 5,
        "start_date": start.isoformat(), "end_date": end.isoformat(),
        "include_published_date": True, "include_answer": False, "include_raw_content": False,
    }
    try:
        response = requests.post("https://api.tavily.com/search", json=body,
                                 headers={"Authorization": f"Bearer {key}"},
                                 timeout=(4, 12), allow_redirects=False)
    except requests.RequestException as exc:
        raise TemporaryDataError("Tavily connection failed.") from exc
    status = response.status_code
    if status == 429 or status >= 500:
        raise TemporaryDataError(f"Tavily temporarily unavailable (HTTP {status}).")
    if status != 200:
        raise DataError(f"Tavily search failed (HTTP {status}). Check the key and available credits.")
    try:
        results = response.json().get("results")
    except (ValueError, AttributeError) as exc:
        raise DataError("Invalid Tavily response.") from exc
    if not isinstance(results, list):
        raise DataError("Missing Tavily results.")
    urls = set(seen)
    titles = set(seen_titles)
    rows = []
    for item in results:
        if not isinstance(item, dict):
            continue
        url, text = item.get("url"), item.get("content")
        if not isinstance(url, str) or not isinstance(text, str) or not text.strip():
            continue
        try:
            parsed = urlsplit(url)
            host = parsed.hostname
        except ValueError:
            continue
        if parsed.scheme not in ("https", "http") or not host or parsed.username is not None:
            continue
        url = parsed._replace(fragment="").geturl()
        day = publication_day(item.get("published_date"))
        title = " ".join(str(item.get("title") or "").split())[:200]
        if url in urls or (title and title.casefold() in titles) or (day and not start <= day <= end):
            continue
        urls.add(url)
        titles.add(title.casefold())
        rows.append(evidence("web_search", ticker, " ".join(text.split())[:850],
                             source=host, title=title or host,
                             url=url, focus=focus, retrieval="tavily", retrieved=as_of,
                             published=day.isoformat() if day else None,
                             publication_unverified=day is None))
        if len(rows) == 3:
            break
    return rows, None
