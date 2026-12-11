import numpy as np
import soundcard as sc

speaker = sc.default_speaker()
print("Default output:", speaker.name)

loop = sc.get_microphone(id=str(speaker.name), include_loopback=True)
print("Play a YouTube video with speech now. Recording 5 seconds...")

with loop.recorder(samplerate=16000, channels=1) as rec:
    data = rec.record(numframes=16000 * 5)

print("Peak level:", round(float(np.abs(data).max()), 4))