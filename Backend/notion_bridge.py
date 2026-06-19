import config
from typing import Any, cast

_client = None


def _get_client():
    """Lazy-load the Notion SDK client."""
    global _client
    if _client is None:
        if not config.NOTION_TOKEN:
            return None
        from notion_client import Client  # This now correctly imports the pip package
        _client = Client(auth=config.NOTION_TOKEN)
    return _client


def is_configured():
    """Check if Notion credentials are set."""
    return bool(config.NOTION_TOKEN and config.NOTION_DATABASE_ID)


# ─────────────────────────────────────────
# READ — query database entries
# ─────────────────────────────────────────
def query(database_id=None, limit=10):
    """Read entries from a Notion database. Returns list of dicts or error string."""
    client = _get_client()
    if not client:
        return "Notion not configured."

    db_id = database_id or config.NOTION_DATABASE_ID
    try:
        response = cast(dict[str, Any], client.data_sources.query(data_source_id=db_id, page_size=limit))
        results = []
        for page in response.get("results", []):
            props = page.get("properties", {})
            entry = {"id": page["id"]}
            for key, val in props.items():
                entry[key] = _extract_property(val)
            results.append(entry)
        return results
    except Exception as e:
        return f"Notion query failed: {e}"


# ─────────────────────────────────────────
# SEARCH — find pages across workspace
# ─────────────────────────────────────────
def search(query_text, limit=5):
    """Search all shared Notion pages. Returns list of titles or error string."""
    client = _get_client()
    if not client:
        return "Notion not configured."

    try:
        response = cast(dict[str, Any], client.search(query=query_text, page_size=limit))
        results = []
        for page in response.get("results", []):
            if page["object"] == "page":
                props = page.get("properties", {})
                title = _find_title(props)
                if title:
                    results.append(title)
        return results
    except Exception as e:
        return f"Notion search failed: {e}"


# ─────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────
def _extract_property(val):
    """Extract a readable value from a Notion property object."""
    t = val.get("type", "")
    if t == "title":
        return val["title"][0]["text"]["content"] if val.get("title") else ""
    elif t == "rich_text":
        return val["rich_text"][0]["text"]["content"] if val.get("rich_text") else ""
    elif t == "checkbox":
        return val.get("checkbox", False)
    elif t == "select":
        return val["select"]["name"] if val.get("select") else ""
    elif t == "date":
        return val["date"]["start"] if val.get("date") else ""
    elif t == "number":
        return val.get("number", "")
    elif t == "status":
        return val["status"]["name"] if val.get("status") else ""
    return str(val.get(t, ""))


def _find_title(props):
    """Find the title field in a page's properties."""
    for key, val in props.items():
        if val.get("type") == "title" and val.get("title"):
            return val["title"][0]["text"]["content"]
    return None
