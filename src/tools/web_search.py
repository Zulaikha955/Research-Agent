"""Web search tool (pure Python, standard library only).

Search order:
1. Tavily, if TAVILY_API_KEY is set in .env (free tier, built for AI agents)
2. Google Search through Gemini, if GEMINI_API_KEY is set
3. DuckDuckGo's HTML page (no key, but may block automated requests)
No compiled dependencies, so it works on locked-down Windows machines.
"""

import html
import json
import os
import re
import urllib.parse
import urllib.request

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/130.0 Safari/537.36"
)
TIMEOUT = 20


def _format(results: list[dict]) -> str:
    if not results:
        return "No results found. Try a different or broader query."
    lines = []
    for i, r in enumerate(results, 1):
        lines.append(f"[{i}] {r['title']}\nURL: {r['url']}\n{r['snippet']}\n")
    return "\n".join(lines)


def _tavily_search(query: str, max_results: int, api_key: str) -> list[dict]:
    payload = json.dumps(
        {"api_key": api_key, "query": query, "max_results": max_results}
    ).encode()
    req = urllib.request.Request(
        "https://api.tavily.com/search",
        data=payload,
        headers={"Content-Type": "application/json", "User-Agent": USER_AGENT},
    )
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        data = json.loads(resp.read().decode())
    return [
        {
            "title": r.get("title", ""),
            "url": r.get("url", ""),
            "snippet": (r.get("content") or "")[:500],
        }
        for r in data.get("results", [])
    ]


def _clean(text: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", text)).strip()


def _real_url(href: str) -> str:
    """DuckDuckGo wraps links as //duckduckgo.com/l/?uddg=<real url>."""
    href = html.unescape(href)
    if "uddg=" in href:
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(href).query)
        return qs.get("uddg", [href])[0]
    if href.startswith("//"):
        return "https:" + href
    return href


def _duckduckgo_search(query: str, max_results: int) -> list[dict]:
    data = urllib.parse.urlencode({"q": query}).encode()
    req = urllib.request.Request(
        "https://html.duckduckgo.com/html/",
        data=data,
        headers={"User-Agent": USER_AGENT},
    )
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        page = resp.read().decode("utf-8", errors="ignore")

    links = re.findall(
        r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>', page, re.S
    )
    snippets = re.findall(
        r'class="result__snippet"[^>]*>(.*?)</(?:a|div)>', page, re.S
    )

    results = []
    for i, (href, title) in enumerate(links):
        url = _real_url(href)
        if "duckduckgo.com/y.js" in url:  # skip ads
            continue
        results.append(
            {
                "title": _clean(title),
                "url": url,
                "snippet": _clean(snippets[i]) if i < len(snippets) else "",
            }
        )
        if len(results) >= max_results:
            break
    return results


def _gemini_google_search(query: str, max_results: int, api_key: str) -> str:
    """Ask Gemini with the built-in Google Search tool; return summary + sources."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    model = os.getenv("GEMINI_SEARCH_MODEL") or os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
    response = client.models.generate_content(
        model=model,
        contents=(
            f"Search the web for: {query}\n"
            "Return the key facts you found as concise bullet points with numbers and dates."
        ),
        config=types.GenerateContentConfig(
            tools=[types.Tool(google_search=types.GoogleSearch())]
        ),
    )

    summary = (response.text or "").strip()
    sources = []
    candidate = response.candidates[0] if response.candidates else None
    meta = getattr(candidate, "grounding_metadata", None)
    for chunk in (getattr(meta, "grounding_chunks", None) or [])[:max_results]:
        web = getattr(chunk, "web", None)
        if web and getattr(web, "uri", None):
            sources.append(f"- {getattr(web, 'title', '') or 'Source'}: {web.uri}")

    if not summary:
        return ""
    return summary + ("\n\nSources:\n" + "\n".join(sources) if sources else "")


def web_search(query: str, max_results: int = 5) -> str:
    """Search the web and return titles, URLs and snippets as text."""
    max_results = max(1, min(int(max_results or 5), 10))
    errors = []

    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
    if tavily_key:
        try:
            results = _tavily_search(query, max_results, tavily_key)
            if results:
                return _format(results)
        except Exception as exc:
            errors.append(f"Tavily: {exc}")

    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if gemini_key:
        try:
            text = _gemini_google_search(query, max_results, gemini_key)
            if text:
                return text
        except Exception as exc:
            errors.append(f"Google Search via Gemini: {exc}")

    try:
        results = _duckduckgo_search(query, max_results)
        if results:
            return _format(results)
    except Exception as exc:
        errors.append(f"DuckDuckGo: {exc}")

    detail = "; ".join(errors) if errors else "no results"
    return f"Search failed for '{query}' ({detail}). Try a different or broader query."
