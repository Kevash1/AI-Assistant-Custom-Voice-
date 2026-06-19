import torchaudio as ta
from chatterbox.tts import ChatterboxTTS

# Load model (downloads ~1.5GB on first run, cached after)
print("Loading model...")
model = ChatterboxTTS.from_pretrained(device="cpu")  # cpu since no GPU

# Your voice sample to clone from
VOICE_SAMPLE = r"Autho_voice.wav"

# Generate cloned speech
wav = model.generate(
    "Calculating optimal response. All systems are functioning within normal parameters. I have analyzed your query and the probability of a successful outcome is high.",
    audio_prompt_path=VOICE_SAMPLE
)

ta.save("test_clone.wav", wav, model.sr)
print("Done! Check test_clone.wav")