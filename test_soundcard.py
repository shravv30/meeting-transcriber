"""Meeting audio helper. Run this file to check that it can be captured."""
import soundcard as sc

from check_mic import SAMPLE_RATE, peak_level


def get_meeting_audio():
    """Whatever is playing in your headphones or speakers."""
    speaker = sc.default_speaker()
    return sc.get_microphone(id=str(speaker.id), include_loopback=True)


if __name__ == "__main__":
    print("Default output:", sc.default_speaker().name)
    print("Play a video with speech now. Recording 5 seconds...")
    with get_meeting_audio().recorder(samplerate=SAMPLE_RATE) as rec:
        audio = rec.record(numframes=5 * SAMPLE_RATE)

    print("Peak level:", round(peak_level(audio), 4))