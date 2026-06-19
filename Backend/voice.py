import os
import re
import wave
import hashlib
import shutil
import tempfile
import subprocess
import numpy as np
import sounddevice as sd
import keyboard
import winsound
from faster_whisper import WhisperModel

import config

# ─────────────────────────────────────────
# INIT WHISPER
# ─────────────────────────────────────────
print("[Voice] Loading Whisper (CPU)...")
_whisper = WhisperModel(config.WHISPER_SIZE, device="cpu", compute_type="int8")
print("[Voice] Whisper ready.")

# Validate Piper model
if not os.path.exists(config.PIPER_MODEL):
    raise FileNotFoundError(f"Piper model not found: {config.PIPER_MODEL}")
if not os.path.exists(config.PIPER_MODEL + ".json"):
    raise FileNotFoundError(f"Piper config not found: {config.PIPER_MODEL}.json")
print(f"[Voice] Piper model: {config.PIPER_MODEL}")


# ─────────────────────────────────────────
# CACHE
# ─────────────────────────────────────────
def _cache_path(text):
    key = hashlib.md5(
        f"{text}_{config.LENGTH_SCALE}_{config.SPEECH_TEMPO}".encode()
    ).hexdigest()
    return os.path.join(config.CACHE_DIR, f"{key}.wav")


# ─────────────────────────────────────────
# LISTEN — hold spacebar, release to transcribe
# ─────────────────────────────────────────
def listen():
    """Record while spacebar is held, transcribe on release. Returns text or None."""
    print("\nHold SPACEBAR to talk, release to send...")
    keyboard.wait('space')
    print("Recording... (release space to stop)")

    chunks = []
    with sd.InputStream(
        samplerate=config.SAMPLE_RATE,
        channels=1,
        dtype='float32',
        blocksize=config.CHUNK_SIZE
    ) as stream:
        while keyboard.is_pressed('space'):
            chunk, _ = stream.read(config.CHUNK_SIZE)
            chunks.append(chunk.copy())

    print("Processing...")
    if not chunks:
        return None

    audio = np.concatenate(chunks, axis=0)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        temp_path = f.name

    with wave.open(temp_path, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(config.SAMPLE_RATE)
        wf.writeframes((audio * 32767).astype(np.int16).tobytes())

    segments, _ = _whisper.transcribe(temp_path, language="en")
    os.unlink(temp_path)

    text = " ".join([s.text for s in segments]).strip()
    return text if text else None


# ─────────────────────────────────────────
# VOICE FILTER — FFmpeg highpass/lowpass/tempo
# ─────────────────────────────────────────
def _apply_filter(input_wav, output_wav):
    """Apply voice filter via FFmpeg. Returns True on success."""
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", input_wav,
                "-filter:a",
                f"highpass=f={config.HIGHPASS_HZ},"
                f"lowpass=f={config.LOWPASS_HZ},"
                f"atempo={config.SPEECH_TEMPO}",
                output_wav
            ],
            capture_output=True, timeout=15
        )
        return os.path.exists(output_wav) and os.path.getsize(output_wav) > 0
    except Exception as e:
        print(f"[Voice] Filter error: {e}")
        return False


# ─────────────────────────────────────────
# SPEAK — Piper TTS → filter → play
# ─────────────────────────────────────────
def speak(text):
    """Convert text to speech and play it."""
    text = re.sub(r'[*_`#]', '', text).replace('\n', ' ').strip()
    if not text:
        return

    print(f"[Voice] Speaking: {text}")

    # Check cache
    cached = _cache_path(text)
    if os.path.exists(cached):
        winsound.PlaySound(cached, winsound.SND_FILENAME)
        return

    raw_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    filtered_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name

    try:
        result = subprocess.run(
            [
                config.PIPER_EXE,
                "--model", config.PIPER_MODEL,
                "--length-scale", str(config.LENGTH_SCALE),
                "--output_file", raw_wav
            ],
            input=text, capture_output=True, text=True, timeout=30
        )

        if result.returncode != 0:
            print(f"[Voice] Piper error: {result.stderr}")
            return

        if not os.path.exists(raw_wav) or os.path.getsize(raw_wav) == 0:
            print("[Voice] Piper produced no output.")
            return

        final = filtered_wav if _apply_filter(raw_wav, filtered_wav) else raw_wav
        shutil.copy(final, cached)
        winsound.PlaySound(final, winsound.SND_FILENAME)

    except subprocess.TimeoutExpired:
        print("[Voice] Piper timed out.")
    except FileNotFoundError:
        print("[Voice] 'piper' not found in PATH.")
    finally:
        for f in [raw_wav, filtered_wav]:
            if os.path.exists(f):
                try:
                    os.unlink(f)
                except OSError:
                    pass
