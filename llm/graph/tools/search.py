import logging

from langchain_core.tools import tool

from .utility_tools import read_webpage

logger = logging.getLogger(__name__)

try:
    from ddgs import DDGS
except Exception:
    DDGS = None

try:
    from langchain_community.tools import DuckDuckGoSearchRun
except Exception:
    DuckDuckGoSearchRun = None


_fallback_search = DuckDuckGoSearchRun() if DuckDuckGoSearchRun else None


def _search_results(query: str, max_results: int = 5) -> list[dict]:
    if DDGS is not None:
        with DDGS() as ddgs:
            return list(ddgs.text(query, max_results=max_results))
    if _fallback_search is not None:
        text = _fallback_search.invoke(query)
        return [{"title": "DuckDuckGo", "href": "", "body": text}]
    return []


@tool
def get_search(query: str, max_results: int = 5) -> str:
    """Search the internet for fresh information."""
    results = _search_results(query, max_results=max_results)
    if not results:
        return "Search tool unavailable right now."
    lines = []
    for item in results[:max_results]:
        title = item.get("title") or "Untitled"
        href = item.get("href") or item.get("url") or ""
        body = item.get("body") or item.get("snippet") or ""
        lines.append(f"- {title} | {href}\n  {body}".strip())
    return "\n".join(lines)


@tool
def web_research(query: str, max_results: int = 3, max_chars_per_page: int = 1800) -> str:
    """Search the web and read top pages. Use when the question needs auto web browsing or fresher context."""
    results = _search_results(query, max_results=max_results)
    if not results:
        return "Web research tool unavailable right now."

    sections = []
    for item in results[:max_results]:
        title = item.get("title") or "Untitled"
        href = item.get("href") or item.get("url")
        body = item.get("body") or item.get("snippet") or ""
        if not href:
            sections.append(f"{title}\n{body}")
            continue
        page_text = read_webpage.invoke({"url": href, "max_chars": max_chars_per_page})
        sections.append(f"{title}\nURL: {href}\nSearch snippet: {body}\nPage extract:\n{page_text}")

    return "\n\n".join(sections)
