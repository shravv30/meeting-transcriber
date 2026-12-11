"""Speech-to-text helpers. Run this file to test transcription with your mic."""
from faster_whisper import WhisperModel

from check_mic import SAMPLE_RATE, get_mic, peak_level

MODEL_SIZE = "small.en"   # English only. "medium.en" is more accurate but slower
LANGUAGE = "en"
# Add names and words used in your meetings, so they are spelled correctly
HINT = "This is a work meeting about projects, tasks and deadlines."


def load_model():
    return WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8")


def transcribe(model, audio):
    """Turn a mono recording into text."""
    audio = audio / max(peak_level(audio), 0.1) * 0.9   # boost quiet speech
    segments, _ = model.transcribe(audio, language=LANGUAGE, vad_filter=True,
                                   beam_size=5, initial_prompt=HINT,
                                   condition_on_previous_text=False)
    # Skip parts the model thinks are noise or is very unsure about
    good = [s.text.strip() for s in segments
            if s.no_speech_prob < 0.6 and s.avg_logprob > -1.0]
    return " ".join(good).strip()


if __name__ == "__main__":
    print("Loading model...")
    model = load_model()
    print("Speak for 8 seconds...")
    with get_mic().recorder(samplerate=SAMPLE_RATE) as rec:
        recording = rec.record(numframes=8 * SAMPLE_RATE)

    print("Transcript:", transcribe(model, recording.mean(axis=1)))