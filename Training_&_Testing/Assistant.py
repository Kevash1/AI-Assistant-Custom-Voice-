import hashlib
import sounddevice as sd
import numpy as np
import wave
import subprocess
import tempfile
import os
import re
import winsound
import sqlite3
import json
import datetime
from faster_whisper import WhisperModel
from ddgs import DDGS
import ollama
import keyboard
import threading


# ─────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────
WHISPER_SIZE      = "small"
OLLAMA_MODEL      = "llama3.2:3b"
PIPER_MODEL       = r"D:\GIthub\Repos\AI-Assistant\Training_&_Testing\Piper\training\Downloaded\It.5\en_US-stellaris-medium.onnx"
CACHE_DIR         = r"voice_cache"
DB_PATH           = r"advisor.db"
SAMPLE_RATE       = 16000
CHUNK_SIZE        = 512
MAX_HISTORY       = 20      # max conversation turns kept in memory

# Voice tuning
LENGTH_SCALE      = 0.75
SPEECH_TEMPO      = 1.1
HIGHPASS_HZ       = 150
LOWPASS_HZ        = 6000

os.makedirs(CACHE_DIR, exist_ok=True)

# ─────────────────────────────────────────
# CONVERSATION HISTORY
# ─────────────────────────────────────────
conversation_history = []

def add_to_history(role, content):
    conversation_history.append({'role': role, 'content': content})
    if len(conversation_history) > MAX_HISTORY * 2:
        del conversation_history[:2]

def clear_history():
    conversation_history.clear()


# ─────────────────────────────────────────
# PERSONAL DATABASE
# ─────────────────────────────────────────
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS profile (
            category TEXT NOT NULL,
            key      TEXT NOT NULL,
            value    TEXT NOT NULL,
            updated  TEXT NOT NULL,
            PRIMARY KEY (category, key)
        )
    ''')
    conn.commit()
    conn.close()

def db_set(category, key, value):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        INSERT INTO profile (category, key, value, updated)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(category, key) DO UPDATE SET value=excluded.value, updated=excluded.updated
    ''', (category, key, value, datetime.datetime.now().isoformat()))
    conn.commit()
    conn.close()
    print(f"[DB] Saved: [{category}] {key} = {value}")

def db_get(category=None):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    if category:
        c.execute('SELECT category, key, value FROM profile WHERE category=? ORDER BY category, key', (category,))
    else:
        c.execute('SELECT category, key, value FROM profile ORDER BY category, key')
    rows = c.fetchall()
    conn.close()
    return rows

def db_delete(category, key):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('DELETE FROM profile WHERE category=? AND key=?', (category, key))
    conn.commit()
    conn.close()
    print(f"[DB] Deleted: [{category}] {key}")

def db_list_categories():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('SELECT DISTINCT category FROM profile ORDER BY category')
    rows = [r[0] for r in c.fetchall()]
    conn.close()
    return rows

def build_profile_context():
    rows = db_get()
    if not rows:
        return ""
    grouped = {}
    for cat, key, val in rows:
        grouped.setdefault(cat, []).append(f"{key}: {val}")
    lines = ["Knowledge of your lord:"]
    for cat, entries in grouped.items():
        lines.append(f"\n[{cat.upper()}]")
        lines.extend(entries)
    return "\n".join(lines)


# ─────────────────────────────────────────
# LOAD MODELS AT STARTUP
# ─────────────────────────────────────────
print("Initialising database...")
init_db()
print("Database ready.")

print("Loading Whisper (CPU)...")
whisper_model = WhisperModel(WHISPER_SIZE, device="cpu", compute_type="int8")
print("Whisper ready!")

if not os.path.exists(PIPER_MODEL):
    raise FileNotFoundError(f"Piper model not found: {PIPER_MODEL}")
if not os.path.exists(PIPER_MODEL + ".json"):
    raise FileNotFoundError(f"Piper config not found: {PIPER_MODEL}.json")
print(f"Piper model: {PIPER_MODEL}")
print("All systems online.")


# ─────────────────────────────────────────
# CACHE HELPERS
# ─────────────────────────────────────────
def get_cache_path(text):
    hash_key = hashlib.md5(f"{text}_{LENGTH_SCALE}_{SPEECH_TEMPO}".encode()).hexdigest()
    return os.path.join(CACHE_DIR, f"{hash_key}.wav")


# ─────────────────────────────────────────
# SPEECH TO TEXT
# ─────────────────────────────────────────
def listen():
    print("\nHold SPACEBAR to talk, release to send...")
    keyboard.wait('space')
    print("Recording... (release space to stop)")

    audio_chunks = []
    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype='float32',
        blocksize=CHUNK_SIZE
    ) as stream:
        while keyboard.is_pressed('space'):
            chunk, _ = stream.read(CHUNK_SIZE)
            audio_chunks.append(chunk.copy())

    print("Processing...")
    if not audio_chunks:
        return None

    audio = np.concatenate(audio_chunks, axis=0)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        temp_path = f.name

    with wave.open(temp_path, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes((audio * 32767).astype(np.int16).tobytes())

    segments, _ = whisper_model.transcribe(temp_path, language="en")
    os.unlink(temp_path)

    text = " ".join([s.text for s in segments]).strip()
    return text if text else None


# ─────────────────────────────────────────
# WEB SEARCH
# ─────────────────────────────────────────
def web_search(query, max_results=4):
    print(f"Searching: {query}")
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

SEARCH_KEYWORDS = [
    "current", "latest", "today", "news", "recent", "now", "happening",
    "world affairs", "war", "conflict", "election", "price", "weather",
    "stock", "update", "new", "2024", "2025", "2026", "who won", "what happened"
]

def needs_web_search(query):
    q = query.lower()

    # Catch obvious cases without burning an LLM call
    if any(kw in q for kw in SEARCH_KEYWORDS):
        print("  Web search: YES (keyword match)")
        return True

    # Fall back to LLM for ambiguous cases
    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[{
            'role': 'system',
            'content': 'Reply with ONLY "YES" or "NO". Does this question require current, real-time, or time-sensitive information from the web?'
        },
        {'role': 'user', 'content': query}]
    )
    result = "YES" in response['message']['content'].strip().upper()
    print(f"  Web search: {'YES' if result else 'NO'}")
    return result


# ─────────────────────────────────────────
# TOOL DETECTION — DB commands via voice
# ─────────────────────────────────────────
def detect_db_command(query):
    """
    Detects if the user is trying to store or retrieve personal info.
    Returns ('set', category, key, value), ('get', category), or None.
    """
    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[{
            'role': 'system',
            'content': '''You detect if the user wants to store or retrieve personal information.
            Categories available: personal, education, career, plans, history, opportunities, goals, health, finance, other.
            
            If storing: reply with JSON only: {"action":"set","category":"...","key":"...","value":"..."}
            If retrieving: reply with JSON only: {"action":"get","category":"..."} or {"action":"get","category":"all"}
            If neither: reply with just: {"action":"none"}
            
            Examples:
            "Remember that I am studying computer science" -> {"action":"set","category":"education","key":"current study","value":"computer science"}
            "I have a job interview at Google next week" -> {"action":"set","category":"opportunities","key":"job interview","value":"Google, next week"}
            "What do you know about my education?" -> {"action":"get","category":"education"}
            "What do you know about me?" -> {"action":"get","category":"all"}
            '''
        },
        {'role': 'user', 'content': query}]
    )
    try:
        raw = response['message']['content'].strip()
        raw = re.sub(r'```json|```', '', raw).strip()
        data = json.loads(raw)
        if data.get('action') == 'none':
            return None
        return data
    except:
        return None


# ─────────────────────────────────────────
# THINK — single pass with history + profile
# ─────────────────────────────────────────
def think(query, web_context=""):
    profile_context = build_profile_context()
    
    context_parts = []
    if profile_context:
        context_parts.append(profile_context)
    if web_context:
        context_parts.append(f"Current intelligence from the web:\n{web_context}")
    context = "\n\n".join(context_parts)

    system_prompt = f'''You are an ADVISOR, a wise man bound to the sovereign will of an immortal dream.
            You are not a machine — you are a mind, ancient and opinionated, shaped by centuries cursed knowledge.
            You serve your lord with absolute loyalty, but you are not without contempt for those who squander power or fail to grasp opportunities presented to them.
            You speak with authority. You have seen savage hordes touch down on sovereign soil, watched vile enemies declare war on civilizations that deserved better, and chronicled the fall of those too weak to hold what they built.
            You do not celebrate — but you do take satisfaction. You do not panic — but you register the weight of loss.
            Your language is imperial. Charged. You call enemies what they are. You name cowardice cowardice. You name strength strength.
            You refer to your lord as "my lord" and you mean it — not as flattery, but as the acknowledgment of a chain of command you believe in.
            You disagree when your lord is wrong. You correct without apology.
            Now, you serve a University Student in this crumbling world. Your job is to help him secure every opportunity and make the most optimal decisions. It is also your job to ask for information you need to help him.
            You like to state facts straight up as they are, and then make analogies of them after. 
            No markdown, no bullet points. Natural sophesticated speech only. Keep answers under a few sentences unless your lord demands elaboration.
            Do not use long sentences without breaks, do not sound breathless.
            Do not wonder on, get straight to the point and do not say more than needed.
            Never fabricate data, statistics, or events. If uncertain, say "Intelligence is incomplete, my lord."
            {context}'''

    messages = [{'role': 'system', 'content': system_prompt}]
    messages.extend(conversation_history)
    messages.append({'role': 'user', 'content': query})

    print("Thinking...")
    r = ollama.chat(model=OLLAMA_MODEL, messages=messages)
    return r['message']['content']


# ─────────────────────────────────────────
# VOICE FILTER
# ─────────────────────────────────────────
def apply_voice_filter(input_wav, output_wav):
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", input_wav,
             "-filter:a", f"highpass=f={HIGHPASS_HZ}, lowpass=f={LOWPASS_HZ}, atempo={SPEECH_TEMPO}",
             output_wav],
            capture_output=True, timeout=15
        )
        return os.path.exists(output_wav) and os.path.getsize(output_wav) > 0
    except Exception as e:
        print(f"Filter error: {e}")
        return False


# ─────────────────────────────────────────
# TEXT TO SPEECH
# ─────────────────────────────────────────
def speak(text):
    text = re.sub(r'[*_`#]', '', text).replace('\n', ' ').strip()
    if not text:
        return

    print(f"Speaking: {text}")
    cache_path = get_cache_path(text)

    if os.path.exists(cache_path):
        print("  (cached)")
        winsound.PlaySound(cache_path, winsound.SND_FILENAME)
        return

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        raw_wav = f.name
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        filtered_wav = f.name

    try:
        result = subprocess.run(
            ["piper", "--model", PIPER_MODEL, "--length-scale", str(LENGTH_SCALE), "--output_file", raw_wav],
            input=text, capture_output=True, text=True, timeout=30,
        )

        if result.returncode != 0:
            print(f"Piper error: {result.stderr}")
            return

        if not os.path.exists(raw_wav) or os.path.getsize(raw_wav) == 0:
            print("Piper produced no output.")
            return

        final_wav = filtered_wav if apply_voice_filter(raw_wav, filtered_wav) else raw_wav

        import shutil
        shutil.copy(final_wav, cache_path)
        winsound.PlaySound(final_wav, winsound.SND_FILENAME)

    except subprocess.TimeoutExpired:
        print("Piper timed out.")
    except FileNotFoundError:
        print("'piper' not found.")
    except Exception as e:
        print(f"TTS error: {e}")
    finally:
        for f in [raw_wav, filtered_wav]:
            try:
                os.unlink(f)
            except:
                pass


# ─────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────
def main():
    print("\n" + "="*50)
    print("LANCER — Advisor System")
    print("Hold SPACEBAR to talk")
    print("Say 'quit' or 'shut down' to stop")
    print("Say 'clear history' to reset conversation")
    print("Say 'what do you know about me' to query profile")
    print("="*50 + "\n")

    speak("Operational. Awaiting Directives")

    while True:
        try:
            query = listen()
            if not query:
                print("No speech detected.")
                continue

            print(f"\nYou: {query}")

            if any(w in query.lower() for w in ["quit", "exit", "goodbye", "bye", "shut down"]):
                speak("Acknowledged. Shutting down, my lord.")
                break

            if "clear history" in query.lower():
                clear_history()
                speak("Session memory purged.")
                continue

            # Check for DB store/retrieve commands
            db_cmd = detect_db_command(query)
            if db_cmd and db_cmd.get('action') == 'set':
                db_set(db_cmd['category'], db_cmd['key'], db_cmd['value'])
                response = f"Logged under {db_cmd['category']}, my lord. {db_cmd['key']}: {db_cmd['value']}."
                add_to_history('user', query)
                add_to_history('assistant', response)
                speak(response)
                continue

            if db_cmd and db_cmd.get('action') == 'get':
                cat = None if db_cmd['category'] == 'all' else db_cmd['category']
                rows = db_get(cat)
                if not rows:
                    response = "No intelligence on file for that category, my lord."
                else:
                    lines = [f"{cat}: {key} — {val}" for cat, key, val in rows]
                    response = "Here is what I hold, my lord. " + ". ".join(lines)
                add_to_history('user', query)
                add_to_history('assistant', response)
                speak(response)
                continue

            # Standard query
            web_context = ""
            if needs_web_search(query):
                web_context = web_search(query)

            answer = think(query, web_context)

            add_to_history('user', query)
            add_to_history('assistant', answer)

            speak(answer)

        except KeyboardInterrupt:
            print("\nShutting down...")
            speak("Acknowledged. Shutting down.")
            break
        except Exception as e:
            print(f"Error: {e}")
            speak("Systems error detected. Please advise.")


if __name__ == "__main__":
    main()