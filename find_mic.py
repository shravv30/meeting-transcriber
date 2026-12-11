"""Records from every microphone to help you find the one that hears you."""
import soundcard as sc

from check_mic import SAMPLE_RATE, peak_level

SECONDS = 3

if __name__ == "__main__":
    print("Keep talking into your headphone mic the whole time.\n")
    for mic in sc.all_microphones():
        try:
            with mic.recorder(samplerate=SAMPLE_RATE) as rec:
                audio = rec.record(numframes=SECONDS * SAMPLE_RATE)
            print(f"peak={peak_level(audio):.4f}  {mic.name}")
        except Exception as e:
            print(f"failed: {mic.name}: {e}")

    print("\nSet the mic with the highest peak as your default input device.")