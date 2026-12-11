import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

SAMPLE_RATE = 16000
SECONDS = 8
DEVICE = 1   # try None first, then 2 or 15 (Microphone Array) if still poor

print("Loading Whisper model...")
model = WhisperModel("base", device="cpu", compute_type="int8")

print(f"Speak now for {SECONDS} seconds...")
audio = sd.rec(int(SECONDS * SAMPLE_RATE), samplerate=SAMPLE_RATE,
               channels=1, dtype="float32", device=DEVICE)
sd.wait()
audio = audio.flatten()

peak = float(np.abs(audio).max())
print("Peak level before boost:", round(peak, 4))

# Normalize only if there's real signal (don't amplify pure noise)
if peak > 0.01:
    audio = audio / peak * 0.9

print("Transcribing...")
segments, info = model.transcribe(audio, language="en", vad_filter=True)

print("\n--- Transcript ---")
for seg in segments:
    print(seg.text.strip())