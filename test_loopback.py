import time
import numpy as np
import sounddevice as sd

STEREO_MIX = 1     # other people's voices (Stereo Mix, MME)
HEADSET_MIC = 2    # your headphone mic (MME)
SECONDS = 6

peaks = {"Stereo Mix": 0.0, "Headset mic": 0.0}

def make_callback(name):
    def callback(indata, frames, time_info, status):
        peaks[name] = max(peaks[name], float(np.abs(indata).max()))
    return callback

print("Play a YouTube video with speech AND talk into your mic.")
print(f"Recording both for {SECONDS} seconds...")

streams = []
for name, idx in [("Stereo Mix", STEREO_MIX), ("Headset mic", HEADSET_MIC)]:
    rate = int(sd.query_devices(idx)["default_samplerate"])
    s = sd.InputStream(samplerate=rate, channels=1, dtype="float32",
                       device=idx, callback=make_callback(name))
    s.start()
    streams.append(s)

time.sleep(SECONDS)

for s in streams:
    s.stop()
    s.close()

for name, peak in peaks.items():
    print(f"{name:12} peak = {peak:.4f}")