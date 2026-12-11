import numpy as np
import sounddevice as sd

SECONDS = 3
candidates = [1, 2, 7, 8, 14, 15, 24]

print("Keep talking continuously into your HEADPHONE mic the whole time.\n")
for idx in candidates:
    info = sd.query_devices(idx)
    rate = int(info["default_samplerate"])
    try:
        audio = sd.rec(int(SECONDS * rate), samplerate=rate,
                       channels=1, dtype="float32", device=idx)
        sd.wait()
        peak = float(np.abs(audio).max())
        print(f"{idx:>2}  peak={peak:.4f}  {info['name']}")
    except Exception as e:
        print(f"{idx:>2}  failed: {e}")