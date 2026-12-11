"""Checks both sources the app listens to: your mic and the meeting audio."""
from check_mic import SAMPLE_RATE, get_mic, peak_level
from test_soundcard import get_meeting_audio

SECONDS = 6


def record_peak(device):
    with device.recorder(samplerate=SAMPLE_RATE) as rec:
        return peak_level(rec.record(numframes=SECONDS * SAMPLE_RATE))


if __name__ == "__main__":
    print(f"Talk into your mic for {SECONDS} seconds...")
    print(f"Mic peak:           {record_peak(get_mic()):.4f}")

    print(f"Now play a video with speech for {SECONDS} seconds...")
    print(f"Meeting audio peak: {record_peak(get_meeting_audio()):.4f}")