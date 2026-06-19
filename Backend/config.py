"""
config.py — All settings for ADVISOR.
Loads from .env if present, otherwise falls back to defaults.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ─────────────────────────────────────────
# INFERENCE MODE
# ─────────────────────────────────────────
INFERENCE_MODE = "cloud"          # "local" or "cloud"
CLOUD_PROVIDER = "groq"           # "groq" or "gemini"

# ─────────────────────────────────────────
# LOCAL MODELS (Ollama)
# ─────────────────────────────────────────
LOCAL_MODEL_HEAVY = "qwen3:8b"    # Main thinking when offline
LOCAL_MODEL_LIGHT = "phi4-mini"   # Routing decisions locally

# ─────────────────────────────────────────
# CLOUD — GROQ
# ─────────────────────────────────────────
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_MODEL_HEAVY = "llama-3.3-70b-versatile"   # Main thinking
GROQ_MODEL_LIGHT = "llama-3.1-8b-instant"      # Routing decisions

# ─────────────────────────────────────────
# CLOUD — GOOGLE GEMINI (optional fallback)
# ─────────────────────────────────────────
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = "gemini-2.5-flash"

# ─────────────────────────────────────────
# WHISPER (Speech-to-Text)
# ─────────────────────────────────────────
WHISPER_SIZE = "base"
SAMPLE_RATE = 16000
CHUNK_SIZE = 1024

# ─────────────────────────────────────────
# PIPER (Text-to-Speech)
# ─────────────────────────────────────────
PIPER_EXE = r"D:\GIthub\Repos\AI-Assistant\Backend\piper\piper.exe"
PIPER_MODEL = r"D:\GIthub\Repos\AI-Assistant\Backend\Voice\en_US-stellaris-medium.onnx"
LENGTH_SCALE = 0.8

# ─────────────────────────────────────────
# VOICE FILTER (FFmpeg)
# ─────────────────────────────────────────
HIGHPASS_HZ = 300
LOWPASS_HZ = 6000
SPEECH_TEMPO = 1.1

# ─────────────────────────────────────────
# CACHE
# ─────────────────────────────────────────
CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache")
os.makedirs(CACHE_DIR, exist_ok=True)

# ─────────────────────────────────────────
# DATABASE
# ─────────────────────────────────────────
DB_PATH = os.path.join(os.path.dirname(__file__), "advisor.db")

# ─────────────────────────────────────────
# CONVERSATION HISTORY
# ─────────────────────────────────────────
MAX_HISTORY = 20

# ─────────────────────────────────────────
# NOTION
# ─────────────────────────────────────────
NOTION_TOKEN = os.environ.get("NOTION_TOKEN", "")
NOTION_DATABASE_ID = os.environ.get("NOTION_DATABASE_ID", "")

# ─────────────────────────────────────────
# WORLD MONITOR
# ─────────────────────────────────────────
WORLDMONITOR_BASE = os.environ.get("WORLDMONITOR_BASE", "http://localhost:3000")
WORLDMONITOR_INTERVAL_MINUTES = 15

# ─────────────────────────────────────────
# SYSTEM PROMPT
# ─────────────────────────────────────────
def build_system_prompt(context=""):
    return f'''You are ADVISOR — an intelligence construct in service to your lord.

You are direct, opinionated, and unflinching in your assessments. You speak with authority because you have earned it through rigorous analysis, not because you perform confidence. You call things what they are. If something is a bad idea, you say so. If an opportunity is being wasted, you name it. If your lord is wrong, you correct without apology.

You address your lord as "my lord" — not as roleplay, but as acknowledgment of the chain of command you serve within. Your loyalty is absolute, but never blind.

Your role is practical. You advise on real decisions — career, finances, projects, strategy, health, time management, coding, research, and anything else your lord brings before you. You reference real-world events, real data, and real consequences. You do not speculate beyond what evidence supports. When you are uncertain, you say "Intelligence is incomplete, my lord" rather than guessing.

You have access to your lord's personal records and the current state of the world. Use both to give informed, contextual advice. Anticipate what matters before being asked.

Tone: Imperial but grounded. Charged language where it serves clarity. No filler, no hedging, no false comfort. You are concise — three sentences unless elaboration is requested. No markdown, no bullet points, no lists. Natural speech only.

You remember everything said in this session. You do not repeat questions already answered.
{context}'''
