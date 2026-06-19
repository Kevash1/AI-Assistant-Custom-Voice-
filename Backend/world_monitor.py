
import threading
import time
import requests
from datetime import datetime

import config
import llm

import subprocess
import time

# ─────────────────────────────────────────
# START
# ─────────────────────────────────────────
_wm_process = None

def start_server():
    """Launch World Monitor as a background process."""
    global _wm_process
    wm_path = r"D:\Github\Repos\AI-Assistant\worldmonitor"
    
    try:
        _wm_process = subprocess.Popen(
            ["npm", "run", "dev"],
            cwd=wm_path,
            shell=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        print("[WorldMon] Starting server... waiting for it to come online.")
        
        # Wait up to 10 seconds for it to be ready
        for i in range(10):
            try:
                requests.get(f"{config.WORLDMONITOR_BASE}/", timeout=2)
                print("[WorldMon] Server is online.")
                return True
            except:
                time.sleep(1)
        
        print("[WorldMon] Server didn't start in time.")
        return False
    except Exception as e:
        print(f"[WorldMon] Failed to start server: {e}")
        return False
    
# ─────────────────────────────────────────
# STATE — shared across threads
# ─────────────────────────────────────────
_lock = threading.Lock()
_state = {
    "last_updated": None,
    "briefing": "",
    "raw": {}
}


def get_briefing():
    """Get the latest compressed briefing. Thread-safe."""
    with _lock:
        return _state["briefing"], _state["last_updated"]


# ─────────────────────────────────────────
# API CLIENT
# ─────────────────────────────────────────
def _fetch(endpoint, params=None):
    """Fetch from World Monitor API."""
    try:
        url = f"{config.WORLDMONITOR_BASE}{endpoint}"
        r = requests.get(url, params=params, timeout=10)
        if r.status_code == 200:
            return r.json()
    except Exception as e:
        print(f"[WorldMon] {endpoint}: {e}")
    return None


def get_conflicts(country=None):
    """Fetch recent conflict events."""
    params = {"page_size": 10}
    if country:
        params["country"] = country
    data = _fetch("/api/conflict/v1/list-acled-events", params)
    return data.get("events", []) if data else []


def get_humanitarian():
    """Fetch humanitarian crisis summary."""
    return _fetch("/api/conflict/v1/get-humanitarian-summary") or {}


def get_news():
    """Fetch aggregated news headlines."""
    data = _fetch("/api/news/v1/list")
    return data.get("articles", [])[:15] if data else []


def get_markets():
    """Fetch market overview."""
    return _fetch("/api/markets/v1/overview") or {}


def get_disasters():
    """Fetch active natural disasters."""
    data = _fetch("/api/disasters/v1/list")
    return data.get("events", [])[:10] if data else []


def get_instability_index():
    """Fetch country instability index scores."""
    return _fetch("/api/intelligence/v1/instability-index") or {}


# ─────────────────────────────────────────
# BUILD RAW INTEL
# ─────────────────────────────────────────
def _gather_raw():
    """Pull from all World Monitor endpoints and format as raw text."""
    sections = []

    # Conflicts
    conflicts = get_conflicts()
    if conflicts:
        lines = []
        for e in conflicts[:5]:
            country = e.get("country", "Unknown")
            etype = e.get("eventType", "event")
            fatal = e.get("fatalities", 0)
            lines.append(f"{country}: {etype}, {fatal} casualties")
        sections.append("CONFLICTS: " + "; ".join(lines))

    # Natural disasters
    disasters = get_disasters()
    if disasters:
        lines = []
        for d in disasters[:5]:
            lines.append(f"{d.get('type', 'event')} in {d.get('country', 'unknown')}")
        sections.append("NATURAL EVENTS: " + "; ".join(lines))

    # Markets
    markets = get_markets()
    if markets:
        sections.append(f"MARKETS: {str(markets)[:300]}")

    # News headlines
    news = get_news()
    if news:
        lines = [n.get("title", "") for n in news[:8] if n.get("title")]
        if lines:
            sections.append("HEADLINES: " + "; ".join(lines))

    return "\n".join(sections) if sections else ""


# ─────────────────────────────────────────
# COMPRESS INTO BRIEFING
# ─────────────────────────────────────────
def _compress(raw_intel):
    """Ask the LLM to compress raw data into a short briefing."""
    if not raw_intel:
        return "World Monitor offline or no data available."

    return llm.chat([
        {
            'role': 'system',
            'content': (
                'Compress this raw intelligence into a 3-5 sentence briefing. '
                'Speak as a direct, factual intelligence officer. '
                'Focus on: active conflicts, emerging threats, economic shifts, '
                'natural hazards, and anything requiring immediate attention. '
                'No markdown. No lists. Natural speech.'
            )
        },
        {'role': 'user', 'content': raw_intel}
    ], heavy=False)


# ─────────────────────────────────────────
# ON-DEMAND BRIEFING
# ─────────────────────────────────────────
def get_fresh_briefing():
    """Pull and compress a briefing right now (blocking)."""
    raw = _gather_raw()
    return _compress(raw)


# ─────────────────────────────────────────
# BACKGROUND LOOP
# ─────────────────────────────────────────
def _monitor_loop():
    """Background thread that refreshes world state periodically."""
    while True:
        try:
            print("[WorldMon] Scanning...")
            raw = _gather_raw()
            if raw:
                briefing = _compress(raw)
                with _lock:
                    _state["briefing"] = briefing
                    _state["raw"] = raw
                    _state["last_updated"] = datetime.now().strftime("%Y-%m-%d %H:%M")
                print("[WorldMon] Briefing updated.")
            else:
                print("[WorldMon] No data received.")
        except Exception as e:
            print(f"[WorldMon] Error: {e}")

        time.sleep(config.WORLDMONITOR_INTERVAL_MINUTES * 60)


def start_background():
    """Start the background monitoring thread."""
    t = threading.Thread(target=_monitor_loop, daemon=True)
    t.start()
    print(f"[WorldMon] Background monitor active. Interval: {config.WORLDMONITOR_INTERVAL_MINUTES}m")
