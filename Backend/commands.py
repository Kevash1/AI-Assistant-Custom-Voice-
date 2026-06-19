"""
commands.py — Detect structured commands from voice input.

Uses the LLM (light model) to parse natural language into actionable commands
for the personal database and Notion. Uses keyword matching for mode switches
and briefing requests (no LLM call needed).
"""

import re
import json
import llm

# ─────────────────────────────────────────
# KEYWORD COMMANDS (no LLM needed)
# ─────────────────────────────────────────
_SHUTDOWN = ["quit", "shut down", "terminate"]
_MODE_CLOUD = ["switch to cloud", "cloud mode", "go online"]
_MODE_LOCAL = ["switch to local", "local mode", "go offline"]
_PROVIDER_GROQ = ["switch to groq", "use groq"]
_PROVIDER_GEMINI = ["switch to gemini", "use gemini"]
_BRIEFING = [
    "world report", "world status", "global briefing",
    "situation report", "sitrep", "what is happening in the world",
    "briefing", "world briefing"
]

def detect_keyword_command(query):
    """
    Check for keyword-based commands. Returns a dict or None.

    Possible returns:
        {"type": "mode", "value": "cloud"}
        {"type": "mode", "value": "local"}
        {"type": "provider", "value": "groq"}
        {"type": "provider", "value": "gemini"}
        {"type": "briefing"}
    """
    q = query.lower()

    for phrase in _MODE_CLOUD:
        if phrase in q:
            return {"type": "mode", "value": "cloud"}
    for phrase in _MODE_LOCAL:
        if phrase in q:
            return {"type": "mode", "value": "local"}
    for phrase in _PROVIDER_GROQ:
        if phrase in q:
            return {"type": "provider", "value": "groq"}
    for phrase in _PROVIDER_GEMINI:
        if phrase in q:
            return {"type": "provider", "value": "gemini"}
    for phrase in _BRIEFING:
        if phrase in q:
            return {"type": "briefing"}

    return None

def detect_shutdown_command(query):
    """
    Check for shoutdown commands. Returns True or False.

    """
    shutdown = False
    q = query.lower()
    for phrase in _SHUTDOWN:
        if phrase in q:
            shutdown = True
    return shutdown


# ─────────────────────────────────────────
# DATABASE COMMANDS (LLM-parsed)
# ─────────────────────────────────────────
def detect_db_command(query):
    """
    Detect if the user wants to store or retrieve personal info.

    Returns a dict with:
        {"action": "set", "category": "...", "key": "...", "value": "..."}
        {"action": "get", "category": "..."} or {"action": "get", "category": "all"}
    Or None if not a DB command.
    """
    raw = llm.chat([
        {
            'role': 'system',
            'content': '''You detect if the user wants to store or retrieve personal information.
Categories: personal, education, career, plans, history, opportunities, goals, health, finance, other.

If storing: reply with JSON only: {"action":"set","category":"...","key":"...","value":"..."}
If retrieving: reply with JSON only: {"action":"get","category":"..."} or {"action":"get","category":"all"}
If neither: reply with just: {"action":"none"}

Examples:
"Remember that I am studying computer science" -> {"action":"set","category":"education","key":"current study","value":"computer science"}
"I have a job interview at Google next week" -> {"action":"set","category":"opportunities","key":"job interview","value":"Google, next week"}
"What do you know about my education?" -> {"action":"get","category":"education"}
"What do you know about me?" -> {"action":"get","category":"all"}
"What's the weather?" -> {"action":"none"}'''
        },
        {'role': 'user', 'content': query}
    ], heavy=False)

    return _parse_json(raw)


# ─────────────────────────────────────────
# NOTION COMMANDS (LLM-parsed)
# ─────────────────────────────────────────
def detect_notion_command(query):
    """
    Detect if the user wants to read from Notion (read-only).

    Returns a dict with:
        {"action": "read", "query": "..."}
        {"action": "search", "query": "..."}
    Or None if not a Notion command.
    """
    raw = llm.chat([
        {
            'role': 'system',
            'content': '''You detect if the user wants to read from Notion.
Reply with JSON only. Notion is read-only — no adding or editing.

If reading/listing: {"action":"read","query":""}
If searching: {"action":"search","query":"..."}
If not Notion related: {"action":"none"}

Examples:
"What's on my Notion board?" -> {"action":"read","query":""}
"Search Notion for project plans" -> {"action":"search","query":"project plans"}
"What's the weather?" -> {"action":"none"}'''
        },
        {'role': 'user', 'content': query}
    ], heavy=False)

    return _parse_json(raw)


# ─────────────────────────────────────────
# HELPER
# ─────────────────────────────────────────
def _parse_json(raw_text):
    """Try to parse JSON from LLM output. Returns dict or None."""
    try:
        cleaned = re.sub(r'```json|```', '', raw_text).strip()
        # Find the first { ... } block
        match = re.search(r'\{.*\}', cleaned, re.DOTALL)
        if not match:
            return None
        data = json.loads(match.group())
        if data.get('action') == 'none':
            return None
        return data
    except (json.JSONDecodeError, AttributeError):
        return None
