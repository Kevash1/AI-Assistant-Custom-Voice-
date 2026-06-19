"""
Merges your original 18 real clips with the Chatterbox-generated clips
into a single training dataset ready for Piper.

Upload the merged_training folder to Google Drive for Colab training.
"""
import os
import shutil

# ============================================================
# SETTINGS — edit these paths
# ============================================================
ORIGINAL_WAV = r"D:\Github\Repos\AI-Assistant\Piper\training\wav"
ORIGINAL_CSV = r"D:\Github\Repos\AI-Assistant\Piper\training\metadata.csv"
GENERATED_WAV = r"D:\Github\Repos\AI-Assistant\Piper\training\generated_wav"
GENERATED_CSV = r"D:\Github\Repos\AI-Assistant\Piper\training\generated_metadata.csv"
MERGED_DIR = r"D:\Github\Repos\AI-Assistant\Piper\training\merged_training"

MERGED_WAV = os.path.join(MERGED_DIR, "wav")
MERGED_CSV = os.path.join(MERGED_DIR, "metadata.csv")

os.makedirs(MERGED_WAV, exist_ok=True)

# Copy original wavs
original_count = 0
for f in os.listdir(ORIGINAL_WAV):
    if f.endswith(".wav"):
        shutil.copy2(os.path.join(ORIGINAL_WAV, f), MERGED_WAV)
        original_count += 1

# Copy generated wavs
gen_count = 0
for f in os.listdir(GENERATED_WAV):
    if f.endswith(".wav"):
        shutil.copy2(os.path.join(GENERATED_WAV, f), MERGED_WAV)
        gen_count += 1

# Merge metadata
all_lines = []

with open(ORIGINAL_CSV, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            all_lines.append(line)

with open(GENERATED_CSV, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            all_lines.append(line)

with open(MERGED_CSV, "w", encoding="utf-8") as f:
    for line in all_lines:
        f.write(line + "\n")

print(f"Original clips:  {original_count}")
print(f"Generated clips: {gen_count}")
print(f"Total clips:     {original_count + gen_count}")
print(f"Metadata entries: {len(all_lines)}")
print(f"\nMerged dataset: {MERGED_DIR}")
print(f"\nUpload this folder to Google Drive as PiperTraining/merged_training")
print(f"Then update the Piper notebook DRIVE_DIR to point at it.")
