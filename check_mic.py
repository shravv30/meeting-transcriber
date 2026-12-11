"""Microphone helpers. Run this file to check that your mic works."""
import numpy as np
import soundcard as sc

SAMPLE_RATE = 16000


def get_mic():
    """The default microphone set in your computer's sound settings."""
    return sc.default_microphone()


def peak_level(audio):
    """Loudness of a recording, from 0.0 (silent) to 1.0 (very loud)."""
    return float(np.abs(audio).max()) if len(audio) else 0.0


if __name__ == "__main__":
    mic = get_mic()
    print("Default microphone:", mic.name)
    print("Speak normally for 5 seconds...")
    with mic.recorder(samplerate=SAMPLE_RATE) as rec:
        audio = rec.record(numframes=5 * SAMPLE_RATE)

    print("Peak level:", round(peak_level(audio), 4))
    print("Playing back what was recorded...")
    sc.default_speaker().play(audio, samplerate=SAMPLE_RATE)