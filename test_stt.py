"""Speech-to-text helpers. Run this file to test transcription with your mic."""
from faster_whisper import WhisperModel

from check_mic import SAMPLE_RATE, get_mic, peak_level

MODEL_SIZE = "small"   # "base" is faster, "small" is more accurate
LANGUAGE = "en"


def load_model():
    return WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8")


def transcribe(model, audio):
    """Turn a mono recording into text."""
    audio = audio / max(peak_level(audio), 0.1) * 0.9   # boost quiet speech
    segments, _ = model.transcribe(audio, language=LANGUAGE, vad_filter=True,
                                   condition_on_previous_text=False)
    return " ".join(s.text.strip() for s in segments).strip()


if __name__ == "__main__":
    print("Loading model...")
    model = load_model()
    print("Speak for 8 seconds...")
    with get_mic().recorder(samplerate=SAMPLE_RATE) as rec:
        recording = rec.record(numframes=8 * SAMPLE_RATE)

    print("Transcript:", transcribe(model, recording.mean(axis=1)))

print("Transcribing...")
segments, info = model.transcribe(audio, language="en", vad_filter=True)

print("\n--- Transcript ---")
for seg in segments:
    print(seg.text.strip())