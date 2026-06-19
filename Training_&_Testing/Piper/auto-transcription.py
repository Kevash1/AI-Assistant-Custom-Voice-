from faster_whisper import WhisperModel
import os

model = WhisperModel("small", device="cpu", compute_type="int8")

# Transcribe all clips in a folder
clips_dir = r"Piper\training\wav"
output = []

for clip in os.listdir(clips_dir):
    if clip.endswith(".wav"):
        segments, _ = model.transcribe(os.path.join(clips_dir, clip))
        text = " ".join([s.text for s in segments]).strip()
        name = clip.replace(".wav", "")
        output.append(f"{name}|{text}")
        print(f"{name}: {text}")

# Save metadata
with open(r"Piper\training\metadata.csv", "w") as f:
    f.write("\n".join(output))

print("Done!")