"""Lists your microphones and speakers."""
import soundcard as sc

if __name__ == "__main__":
    print("Microphones:")
    for mic in sc.all_microphones():
        print("  ", mic.name)

    print("\nSpeakers:")
    for speaker in sc.all_speakers():
        print("  ", speaker.name)

    print("\nDefault mic:    ", sc.default_microphone().name)
    print("Default speaker:", sc.default_speaker().name)