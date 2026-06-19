import sqlite3
import config

# ─────────────────────────────────────────
# CONVERSATION HISTORY (session-only)
# ─────────────────────────────────────────
_history = []

def add_to_history(role, content):
    """Add a message to conversation history."""
    _history.append({"role": role, "content": content})
    # Keep capped
    while len(_history) > config.MAX_HISTORY * 2:
        _history.pop(0)

def get_history():
    """Return the current conversation history."""
    return list(_history)

def clear_history():
    """Reset conversation history."""
    _history.clear()


# ─────────────────────────────────────────
# PERSONAL DATABASE (persistent)
# ─────────────────────────────────────────
_CATEGORIES = [
    "personal", "education", "career", "plans",
    "history", "opportunities", "goals",
    "health", "finance", "other"
]

def _get_db():
    conn = sqlite3.connect(config.DB_PATH)
    conn.execute('''
        CREATE TABLE IF NOT EXISTS profile (
            category TEXT,
            key TEXT,
            value TEXT,
            UNIQUE(category, key)
        )
    ''')
    conn.commit()
    return conn

def store(category, key, value):
    """Store a personal fact."""
    conn = _get_db()
    conn.execute(
        "INSERT OR REPLACE INTO profile (category, key, value) VALUES (?, ?, ?)",
        (category, key, value)
    )
    conn.commit()
    conn.close()

def retrieve(category="all"):
    """Retrieve personal facts. Pass 'all' for everything."""
    conn = _get_db()
    if category == "all":
        rows = conn.execute("SELECT category, key, value FROM profile ORDER BY category").fetchall()
    else:
        rows = conn.execute(
            "SELECT category, key, value FROM profile WHERE category = ?", (category,)
        ).fetchall()
    conn.close()
    return rows

def build_profile_context():
    """Build a text summary of the personal database for injection into the system prompt."""
    rows = retrieve("all")
    if not rows:
        return ""
    lines = [f"{cat}: {key} — {val}" for cat, key, val in rows]
    return "Personal records on file:\n" + "\n".join(lines)


# Ensure DB exists on import
_get_db().close()
