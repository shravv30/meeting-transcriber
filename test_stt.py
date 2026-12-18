"""Speech-to-text helpers. Run this file to test transcription with your mic."""
import re

from faster_whisper import WhisperModel

from check_mic import SAMPLE_RATE, get_mic, peak_level

MODEL_SIZE = "small.en"   # English only. "medium.en" is more accurate but slower
LANGUAGE = "en"
# Add names and words used in your meetings, so they are spelled correctly.
# Keep it empty ("") unless you need it: on silence, Whisper can repeat this text back.
HINT = ""

# Whisper often "hears" these in silence or background noise. They are dropped
# when they are the whole phrase. Delete a word from this list if you want to keep it.
HALLUCINATIONS = {
    "thank you", "thanks", "thank you for watching", "thanks for watching",
    "you", "bye", "bye bye", "please subscribe", "subscribe",
}


def load_model():
    return WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8")


def _clean(text):
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def _is_junk(text):
    """True for phrases Whisper makes up from silence or noise."""
    cleaned = _clean(text)
    if not cleaned or cleaned in HALLUCINATIONS:
        return True
    return bool(HINT) and cleaned == _clean(HINT)


def transcribe(model, audio):
    """Turn a mono recording into text."""
    audio = audio / max(peak_level(audio), 0.1) * 0.9   # boost quiet speech
    segments, _ = model.transcribe(audio, language=LANGUAGE, vad_filter=True,
                                   beam_size=5, initial_prompt=HINT or None,
                                   condition_on_previous_text=False)
    # Skip parts the model thinks are noise or is very unsure about
    good = [s.text.strip() for s in segments
            if s.no_speech_prob < 0.5 and s.avg_logprob > -0.8]
    text = " ".join(good).strip()
    return "" if _is_junk(text) else text


if __name__ == "__main__":
    print("Loading model...")
    model = load_model()
    print("Speak for 8 seconds...")
    with get_mic().recorder(samplerate=SAMPLE_RATE) as rec:
        recording = rec.record(numframes=8 * SAMPLE_RATE)

    print("Transcript:", transcribe(model, recording.mean(axis=1)))