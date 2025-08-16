import os
import subprocess
import librosa
import whisper
from PIL import Image, ImageDraw
from tqdm import tqdm

AUDIO_FILE = "trancescribe.wav"
FRAME_RATE = 24
IMG_SIZE = (512, 512)
OUTPUT_DIR = "mouth_frames"

y, sr = librosa.load(AUDIO_FILE, sr=16000)
duration = librosa.get_duration(y=y, sr=sr)
total_frames = int(FRAME_RATE * duration)

model = whisper.load_model("tiny")
result = model.transcribe(AUDIO_FILE, word_timestamps=True)

timeline = []
for segment in result["segments"]:
    for word in segment["words"]:
        start, end, wtext = word["start"], word["end"], word["word"]
        letters = list(wtext.strip().upper())
        if not letters:
            continue
        duration_per_letter = (end - start) / len(letters)
        for i, letter in enumerate(letters):
            l_start = start + i * duration_per_letter
            l_end = l_start + duration_per_letter
            timeline.append((l_start, l_end, letter))

def draw_mouth(symbol, size=IMG_SIZE):
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    w, h = size
    cx, cy = w // 2, h // 2
    if symbol in ["A", "E"]:
        draw.ellipse((cx-80, cy-150, cx+80, cy+150), fill=(255, 0, 0, 255))
    elif symbol in ["M", "B", "P"]:
        draw.rectangle((cx-80, cy-20, cx+80, cy+20), fill=(0, 255, 0, 255))
    elif symbol in ["O", "U"]:
        draw.ellipse((cx-80, cy-80, cx+80, cy+80), fill=(0, 0, 255, 255))
    elif symbol in ["I", "Y"]:
        draw.rectangle((cx-120, cy-40, cx+120, cy+40), fill=(255, 255, 0, 255))
    else:
        draw.ellipse((cx-50, cy-50, cx+50, cy+50), fill=(200, 200, 200, 255))
    return img

os.makedirs(OUTPUT_DIR, exist_ok=True)

for i in tqdm(range(total_frames), desc="Rendering"):
    t = i / FRAME_RATE
    active_symbol = None
    for start, end, letter in timeline:
        if start <= t <= end:
            active_symbol = letter
            break
    if active_symbol is None:
        active_symbol = " "
    frame = draw_mouth(active_symbol)
    frame.save(os.path.join(OUTPUT_DIR, f"frame_{i:04d}.png"))

subprocess.run([
    "ffmpeg", "-y", "-framerate", str(FRAME_RATE),
    "-i", f"{OUTPUT_DIR}/frame_%04d.png",
    "-c:v", "libx264", "-pix_fmt", "yuva420p",
    "mouth_video.mp4"
])
