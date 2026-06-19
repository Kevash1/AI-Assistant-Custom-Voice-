import torch
import torchaudio as ta
import librosa
from chatterbox.tts import ChatterboxTTS

VOICE_SAMPLE = r"Autho_voice.wav"
EMBEDDING_PATH = r"voice_embedding.pt"

print("Loading model...")
model = ChatterboxTTS.from_pretrained(device="cpu")

print("Extracting voice embedding...")
# Load audio the same way Chatterbox does internally
audio, sr = librosa.load(VOICE_SAMPLE, sr=24000)

# Extract the embedding using Chatterbox's internal voice encoder
ref_dict = model.s3gen.embed_ref(
    torch.from_numpy(audio).unsqueeze(0),
    ref_sr=24000
)

# Save permanently to disk
torch.save(ref_dict, EMBEDDING_PATH)
print(f"Embedding saved to {EMBEDDING_PATH}")
print("Done! You never need voice_sample.wav again.")