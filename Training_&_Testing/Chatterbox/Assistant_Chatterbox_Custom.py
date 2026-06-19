import hashlib
import sounddevice as sd
import numpy as np
import wave
import subprocess
import tempfile
import os
import re
import winsound
import torch
import torchaudio as ta
from chatterbox.tts import ChatterboxTTS
from faster_whisper import WhisperModel
from duckduckgo_search import DDGS
import ollama
import keyboard
import shutil


# ─────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────
WHISPER_SIZE      = "small"
OLLAMA_MODEL      = "llama3.1:8b"
VOICE_SAMPLE      = r"Autho_voice.wav"
EMBEDDING_PATH    = r"voice_embedding.pt"
CACHE_DIR         = r"voice_cache"
SAMPLE_RATE       = 16000
CHUNK_SIZE = 512

os.makedirs(CACHE_DIR, exist_ok=True)

# ─────────────────────────────────────────
# LOAD MODELS AT STARTUP
# ─────────────────────────────────────────
print("Loading voice embedding...")
voice_embedding = torch.load(EMBEDDING_PATH, map_location="cpu")
print("Voice embedding ready!")

print("Loading Whisper (CPU)...")
whisper_model = WhisperModel(WHISPER_SIZE, device="cpu", compute_type="int8")
print("Whisper ready!")

print(f"Loading Chatterbox on (CPU)...")
tts_model = ChatterboxTTS.from_pretrained(device="cpu")
print("Chatterbox ready!")

# ─────────────────────────────────────────
# CACHE HELPERS
# ─────────────────────────────────────────
def get_cache_path(text):
    hash_key = hashlib.md5(text.encode()).hexdigest()
    return os.path.join(CACHE_DIR, f"{hash_key}.wav")

# ─────────────────────────────────────────
# SPEECH TO TEXT
# ─────────────────────────────────────────
def listen():
    print("\nHold SPACEBAR to talk, release to send...")

    # Wait for spacebar to be pressed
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
    print(f"Searching web for: {query}")
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))

        if not results:
            return "No web results found."

        formatted = ""
        for i, r in enumerate(results, 1):
            formatted += f"\nResult {i}:\n"
            formatted += f"Title: {r.get('title', '')}\n"
            formatted += f"Summary: {r.get('body', '')}\n"
            formatted += f"Source: {r.get('href', '')}\n"

        return formatted
    except Exception as e:
        return f"Web search failed: {str(e)}"


# ─────────────────────────────────────────
# DECIDE IF WEB SEARCH NEEDED
# ─────────────────────────────────────────
def needs_web_search(query):
    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[{
            'role': 'system',
            'content': '''You decide if a question needs a web search.
            Reply with ONLY "YES" or "NO". Nothing else.
            Search needed for: current events, news, prices, weather,
            recent releases, live data, anything time-sensitive.
            No search needed for: general knowledge, math,
            definitions, history, coding help, casual conversation.'''
        },
        {
            'role': 'user',
            'content': f"Does this need a web search? Question: {query}"
        }]
    )
    answer = response['message']['content'].strip().upper()
    return "YES" in answer


# ─────────────────────────────────────────
# SELF CORRECTING LLM
# ─────────────────────────────────────────
def think(query, web_context=""):

    context = ""
    if web_context:
        context = f"\n\nCurrent information from the web:\n{web_context}\nUse this to inform your answer."

    # Pass 1 - Initial answer
    print("Thinking...")
    r1 = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[{
            'role': 'system',
            'content': f'''You are a helpful voice assistant.
            You only state facts you are confident about.
            If you are unsure about something, say "I am not certain about that."
            If you don't know something, say "I don't know" rather than guessing.
            Never make up information, statistics, names, or dates.
            No markdown, no bullet points, no lists.
            Speak naturally and keep answers under 3 sentences.
            You are a strict fact checker.
            {context}'''
        },
        {'role': 'user', 'content': query}]
    )
    initial = r1['message']['content']

    # Pass 2 - Self check
    print("Self-checking...")
    r2 = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[{
            'role': 'system',
            'content': '''You are a strict fact checker.
            Look specifically for:
            - Made up statistics or numbers
            - Incorrect dates or names  
            - Overconfident claims about uncertain things
            - Information that could have changed recently
            If the answer is accurate reply only with "CORRECT".
            If there are ANY doubts reply with the specific issue.
            Be very critical.'''
        },
        {
            'role': 'user',
            'content': f"Question: {query}\nAnswer: {initial}"
        }]
    )
    critique = r2['message']['content']

    if "CORRECT" in critique.upper():
        print("Answer verified")
        return initial

    # Pass 3 - Corrected answer
    print("Correcting...")
    r3 = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[{
            'role': 'system',
            'content': '''Give a corrected final answer.
            Natural speech only, no markdown or lists.
            Keep it under 3 sentences.'''
        },
        {
            'role': 'user',
            'content': f"""
                Question: {query}
                Original answer: {initial}
                Issues: {critique}
                Give the corrected spoken answer:
            """
        }]
    )
    return r3['message']['content']


# ─────────────────────────────────────────
# TEXT TO SPEECH — cloned voice + machine FX
# ─────────────────────────────────────────
def speak(text):
    text = re.sub(r'[*_`#]', '', text)
    text = text.replace('\n', ' ').strip()
    print(f"Speaking: {text}")

    cache_path = get_cache_path(text)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        out_wav = f.name

    try:
        if os.path.exists(cache_path):
            print("  (cached)")
            winsound.PlaySound(cache_path, winsound.SND_FILENAME)
        else:
            # Use pre-loaded embedding directly — no WAV file needed
            with torch.no_grad():
                wav = tts_model.s3gen.inference(
                    text=text,
                    ref_dict=voice_embedding
                )

            ta.save(out_wav, wav.unsqueeze(0).cpu(), tts_model.sr)
            shutil.copy(out_wav, cache_path)
            winsound.PlaySound(out_wav, winsound.SND_FILENAME)

    except Exception as e:
        print(f"TTS error: {e} — falling back to WAV file")
        # Fallback to WAV file if embedding approach errors
        try:
            wav = tts_model.generate(text, audio_prompt_path=VOICE_SAMPLE)
            ta.save(out_wav, wav, tts_model.sr)
            shutil.copy(out_wav, cache_path)
            winsound.PlaySound(out_wav, winsound.SND_FILENAME)
        except Exception as e2:
            print(f"Fallback failed: {e2}")
    finally:
        try:
            os.unlink(out_wav)
        except:
            pass
# ─────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────
def main():
    print("\n" + "="*50)
    print("Assistant Ready")
    print("Speak after the Listening prompt")
    print("Say 'quit' or 'goodbye' to stop")
    print("Ctrl+C to force quit")
    print("="*50 + "\n")

    speak("Hello. I am online and ready to assist.")

    while True:
        try:
            query = listen()

            if not query:
                print("No speech detected, listening again...")
                continue

            print(f"\nYou said: {query}")

            if any(word in query.lower() for word in ["quit", "exit", "goodbye", "bye"]):
                speak("Shutting down. Goodbye.")
                break

            web_context = ""
            if needs_web_search(query):
                web_context = web_search(query)

            answer = think(query, web_context)
            speak(answer)

        except KeyboardInterrupt:
            print("\nShutting down...")
            speak("Shutting down. Goodbye.")
            break
        except Exception as e:
            print(f"Error: {e}")
            speak("I encountered an error. Please try again.")


if __name__ == "__main__":
    main()