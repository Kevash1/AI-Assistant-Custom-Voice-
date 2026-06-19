import torchaudio as ta
from chatterbox.tts import ChatterboxTTS
import os
import time

# ============================================================
# SETTINGS — edit these paths
# ============================================================
VOICE_SAMPLE = r"D:\GIthub\Repos\AI-Assistant\Autho_voice.wav"
OUTPUT_DIR = r"D:\Github\Repos\AI-Assistant\Piper\training\generated_wav"
METADATA_FILE = r"D:\Github\Repos\AI-Assistant\Piper\training\generated_metadata.csv"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading model...")
model = ChatterboxTTS.from_pretrained(device="cpu")
print(f"Model loaded. Sample rate: {model.sr}")

SENTENCES = [
    "The quick brown fox jumped gracefully over the lazy sleeping dog.",
    "She sells exotic seashells along the beautiful southern seashore.",
    "Please call Stella and ask her about the journey to the mountains.",
    "A huge red dragon flew swiftly through the dark thundering clouds.",
    "Would you mind passing the yellow butter and the warm crusty bread?",
    "The jovial wizard quickly examined the big frozen waterfall.",
    "Every morning I watch the bright orange sunrise from my quiet balcony.",
    "Sixty zippers were quickly picked from the woven jute bag.",
    "The phantom of the opera sang with a voice both chilling and divine.",
    "Can you bring those three thick leather books to the library?",
    "She thrust her sword through the narrow gap between the ancient stones.",
    "My brother struggled to measure the width of the azure blue river.",
    "The gorgeous church bells rang throughout the village at exactly noon.",
    "How much wood would a woodchuck chuck if a woodchuck could chuck wood?",
    "Bright vixens jump and dance with quick flowing zigzag rhythms.",
    "Five or six big jet planes zoomed quietly over the western tower.",
    "The enthusiastic young journalist captured an exclusive photograph.",
    "A rough cough and a thoughtful plough brought trouble enough.",
    "The special treasury department published the official annual report.",
    "Joyful children dashed through the magnificent splashing fountain.",
    "Beneath the smooth surface lurked an extremely dangerous creature.",
    "The symphony orchestra performed a breathtaking crescendo at dusk.",
    "Pack my box with five dozen jugs of liquid wax.",
    "The vengeful knight charged fearlessly through the crumbling fortress.",
    "Do you genuinely believe that extraordinary claim without evidence?",
    "Thousands of shimmering stars stretched across the vast midnight sky.",
    "The physician prescribed a mixture of herbs and natural vitamins.",
    "Crazy Frederick bought many very exquisite opal jewels.",
    "The distinguished professor authored a comprehensive philosophical treatise.",
    "We gathered mushrooms and blackberries from the misty autumn forest.",
    "Her luxurious clothing was purchased from an exclusive boutique.",
    "The strength of the earthquake shattered windows throughout the region.",
    "Judge my vow to fix the quirky blazing temperature controls.",
    "Anxious passengers squeezed through the congested airport terminal.",
    "The bushes and shrubs alongside the pathway bloomed with purple flowers.",
    "Twelve twins twirled twenty twisted threads around the thick timber.",
    "The ruthless emperor crushed all opposition with overwhelming force.",
    "A mysterious stranger whispered something urgent in the shadowy alley.",
    "The combination of cinnamon and vanilla creates an exquisite aroma.",
    "Lightning zigzagged across the horizon while thunder shook the earth.",
    "The municipal government authorized construction of the new gymnasium.",
    "Fresh French fried fish fillets are fabulous Friday food.",
    "The philosophical question perplexed even the most distinguished scholars.",
    "Six sleek swans swam swiftly southward across the shining sea.",
    "The burglar plunged through the hedge and stumbled on the rough terrain.",
    "An awkward xylophone solo echoed through the empty auditorium.",
    "The ancient Egyptian pharaoh commissioned a monumental pyramid.",
    "Which wristwatch is the Swiss wristwatch that you wished to purchase?",
    "A gentle breeze drifted through the open window carrying jasmine scent.",
    "The exponential growth of technology has transformed civilization.",
    "Bright azure butterflies danced above the lush green meadow.",
    "The circumnavigation voyage required extraordinary courage and perseverance.",
    "Three free throws from the foul line secured their championship victory.",
    "The juxtaposition of wealth and poverty shocked the foreign visitors.",
    "She methodically organized the voluminous archives of historical documents.",
    "The blacksmith rhythmically hammered the glowing iron on his anvil.",
    "Pneumonia and other respiratory illnesses spread during the harsh winter.",
    "The boisterous crowd cheered enthusiastically as the champions celebrated.",
    "Through thorough thought and tough determination he triumphed.",
    "The queue of vehicles stretched from the bridge to the furthest junction.",
    "Gazelles sprinted with unbelievable agility across the scorched savannah.",
    "The psychological evaluation revealed a surprisingly optimistic outlook.",
    "Crisp autumn leaves crunched beneath our boots on the winding trail.",
    "The magnificent architecture showcased influences from multiple civilizations.",
    "Jealous rivals conspired to sabotage the ambitious exploration project.",
    "A cacophony of squawking parrots erupted from the tropical canopy.",
    "The pharmaceutical company acknowledged the unprecedented breakthrough.",
    "Wistful memories of childhood summers lingered throughout the evening.",
    "The onomatopoeia of buzzing bees filled the drowsy afternoon air.",
    "Surveillance cameras captured the suspicious exchange near the warehouse.",
    "Thick fog enveloped the harbour obscuring the approaching fishing vessels.",
    "The choreographer orchestrated an absolutely mesmerizing ballet performance.",
    "Vague murmurs echoed through the labyrinthine underground passages.",
    "The questionnaire investigated demographic characteristics of the population.",
    "Exhilarating whitewater rapids challenged the experienced kayaking group.",
    "Fluorescent lights flickered ominously in the abandoned psychiatric ward.",
    "The conscientious objector articulated his philosophical opposition eloquently.",
    "Rough textured burlap contrasted sharply with the smooth satin ribbon.",
    "The entrepreneurial venture capitalist financed several innovative startups.",
    "Quizzical expressions appeared on their faces when the magician vanished.",
    "The dilapidated warehouse sheltered fugitives from the catastrophic blizzard.",
    "Effervescent champagne bubbles rose gracefully through the crystal flute.",
    "The exhaustive investigation uncovered a sophisticated international conspiracy.",
    "Shriveled chrysanthemums drooped alongside the neglected garden pathway.",
    "The ambidextrous surgeon performed the delicate procedure with precision.",
    "Obscure hieroglyphics adorned the subterranean chamber beneath the sphinx.",
    "The unquenchable thirst for knowledge drove her academic achievements.",
    "Rhythmic drumbeats reverberated through the sprawling amphitheatre at twilight.",
    "The juxtaposed photographs illustrated the neighborhood transformation vividly.",
    "Spectacular fireworks illuminated the obsidian sky above the celebrating throng.",
    "The ventriloquist extraordinary performance bewildered the captivated audience.",
    "Crispy pancakes drizzled with maple syrup vanished from the breakfast table.",
    "The infrastructure rehabilitation project exceeded its original budget substantially.",
    "Whispering willows swayed hypnotically beside the tranquil flowing stream.",
    "The seismograph registered tremors from the volcanic eruption offshore.",
    "Provocative graffiti covered the crumbling concrete beneath the overpass.",
    "The distinguished ambassador negotiated a comprehensive bilateral agreement.",
    "Shimmering quicksilver pooled in the fractured thermometer on the shelf.",
    "The idiosyncratic professor delivered an unforgettable lecture on astrophysics.",
    "Ferocious blizzards paralyzed transportation throughout the northeastern corridor.",
    "The kaleidoscopic sunset painted the sky in magnificent shades of violet.",
    "Synchronized swimmers executed their breathtaking choreography flawlessly.",
    "The archaeological excavation unearthed a remarkably preserved bronze sculpture.",
]

total = len(SENTENCES)
metadata_lines = []
failed = []
start_time = time.time()

print(f"\nGenerating {total} sentences...\n")

for i, sentence in enumerate(SENTENCES):
    filename = f"gen_{i+1:04d}.wav"
    filepath = os.path.join(OUTPUT_DIR, filename)

    try:
        wav = model.generate(sentence, audio_prompt_path=VOICE_SAMPLE)
        ta.save(filepath, wav, model.sr)
        metadata_lines.append(f"{filename}|{sentence}")

        elapsed = time.time() - start_time
        avg = elapsed / (i + 1)
        remaining = avg * (total - i - 1)
        mins = int(remaining // 60)
        secs = int(remaining % 60)
        print(f"[{i+1}/{total}] {filename} (~{mins}m {secs}s remaining)")

    except Exception as e:
        print(f"[{i+1}/{total}] FAILED: {filename} - {e}")
        failed.append((filename, sentence, str(e)))

# Write generated metadata
with open(METADATA_FILE, "w", encoding="utf-8") as f:
    for line in metadata_lines:
        f.write(line + "\n")

elapsed_total = time.time() - start_time
mins = int(elapsed_total // 60)
secs = int(elapsed_total % 60)

print(f"\nDone! Generated {len(metadata_lines)} files in {mins}m {secs}s")
if failed:
    print(f"Failed: {len(failed)} files")

print(f"\nWAV files: {OUTPUT_DIR}")
print(f"Metadata:  {METADATA_FILE}")
print(f"\nNext step: merge with your original metadata.csv and wav/ folder,")
print(f"then upload to Google Drive for Piper training.")
