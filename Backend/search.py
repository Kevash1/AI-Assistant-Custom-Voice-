"""
search.py — Web search via DuckDuckGo and LLM-based search decision.
"""

from ddgs import DDGS
import llm

# ─────────────────────────────────────────
# WEB SEARCH
# ─────────────────────────────────────────
def web_search(query, max_results=4):
    """Search the web and return formatted results."""
    print(f"[Search] Searching: {query}")
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
        if not results:
            return "No results found."
        formatted = ""
        for i, r in enumerate(results, 1):
            formatted += f"\nResult {i}:\nTitle: {r.get('title', '')}\n"
            formatted += f"Summary: {r.get('body', '')}\nSource: {r.get('href', '')}\n"
        return formatted
    except Exception as e:
        return f"Web search failed: {str(e)}"


# ─────────────────────────────────────────
# DECIDE IF SEARCH IS NEEDED
# ─────────────────────────────────────────
def needs_search(query):
    """Ask the LLM whether a query needs a web search. Returns bool."""
    result = llm.chat([
        {
            'role': 'system',
            'content': (
                'Reply with ONLY "YES" or "NO".' 
                'Does this question require current, real-time, '
                'or time-sensitive information from the web?'
                'would searching online better your results?'
            )
        },
        {'role': 'user', 'content': query}
    ], heavy=False) or ""

    decision = "YES" in result.strip().upper()
    print(f"[Search] Web search needed: {'YES' if decision else 'NO'}")
    return decision
