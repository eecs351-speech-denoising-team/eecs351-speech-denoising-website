"""Run our two classical denoisers on the bundled office recording."""
from pathlib import Path
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code"))
import dsp
from quality_metrics import si_sdr


def read_office(kind):
    rate, pcm = wavfile.read(ROOT / "assets" / "audio" / kind / "p257_017.wav")
    if rate != 48000 or pcm.ndim != 1 or pcm.dtype != np.int16:
        raise ValueError("Expected the bundled 48 kHz, mono, 16-bit recording")
    return resample_poly(pcm.astype(np.float64) / 32768, 1, 3)


def main():
    noisy = read_office("noisy")
    tracks = {"noisy": noisy, "fir": dsp.fir_bandpass(noisy), "wiener": dsp.wiener_dd(noisy)}
    clean = read_office("clean")
    out = ROOT / "outputs" / "quick_demo"
    out.mkdir(parents=True, exist_ok=True)
    gain = 0.95 / max(np.max(np.abs(x)) for x in [clean, *tracks.values()])
    print("p257_017 | office noise | nominal input SNR 2.5 dB")
    for name, x in tracks.items():
        # Exclude the same 256 boundary samples from each end for every system.
        print(f"{name:7s} SI-SDR {si_sdr(clean[256:-256], x[256:-256]):6.2f} dB")
    for name, x in dict(tracks, clean=clean).items():
        wavfile.write(out / f"{name}.wav", dsp.FS, np.rint(x * gain * 32767).astype(np.int16))
    print(f"Four gain-matched WAVs saved to {out}")


if __name__ == "__main__":
    main()
