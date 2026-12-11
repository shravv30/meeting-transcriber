import sounddevice as sd
import numpy as np

print(sd.query_devices())
print("\nDefault input device index:", sd.default.device[0])

SAMPLE_RATE = 16000
print("\nSpeak normally for 5 seconds...")
audio = sd.rec(5 * SAMPLE_RATE, samplerate=SAMPLE_RATE, channels=1, dtype="float32")
sd.wait()

print("Peak level:", round(float(np.abs(audio).max()), 4))
print("Playing back what was recorded...")
sd.play(audio, SAMPLE_RATE)
sd.wait()