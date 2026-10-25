"""Smoke test: synthetic Suno-like vs human-like signals must separate.

Run: PYTHONPATH=. python tests/test_features.py
"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from suno_radar.features import analyze  # noqa: E402

SR = 48000
DUR = 6.0
rng = np.random.default_rng(AI2G_SEED if "AI2G_SEED" in dir() else 369)


def _band_noise(sr, lo, hi, n):
    """White noise FFT-masked to [lo, hi] Hz -> flat spectrum in band."""
    x = rng.standard_normal(n)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1 / sr)
    X[(f < lo) | (f > hi)] = 0
    y = np.fft.irfft(X, n)
    return y / (np.max(np.abs(y)) or 1.0)


def _tone_bed(sr, n):
    t = np.arange(n) / sr
    y = sum(np.sin(2 * np.pi * f * t) for f in (220, 440, 880, 5000))
    return y / (np.max(np.abs(y)) or 1.0)


def make(kind):
    n = int(SR * DUR)
    y = 0.7 * _tone_bed(SR, n)
    if kind == "suno_like":
        # Haze: flat noise block 8-16k; nothing above 16k (brickwall).
        y += 0.15 * _band_noise(SR, 8000, 16000, n)
    else:
        # Human: tonal sparkle in 8-16k + real air band 16-22k.
        t = np.arange(n) / SR
        for f in (9000, 11000, 13000):
            y += 0.03 * np.sin(2 * np.pi * f * t)
        y += 0.10 * _band_noise(SR, 16000, 22000, n)
    return y / (np.max(np.abs(y)) or 1.0)


def main():
    results = {}
    with tempfile.TemporaryDirectory() as td:
        for kind in ("suno_like", "human_like"):
            p = os.path.join(td, kind + ".wav")
            import scipy.io.wavfile as wav
            wav.write(p, SR, (make(kind) * 32767).astype(np.int16))
            r = analyze(p)
            results[kind] = r
            print(kind, "->", "ai_likeness", r["ai_likeness"],
                  "brick16_db", r["brick16_db"], "haze", r["haze_8_16k_flatness"])

    gap = results["suno_like"]["ai_likeness"] - results["human_like"]["ai_likeness"]
    print("separation gap:", round(gap, 3))
    assert gap > 0.3, "synthetic classes failed to separate"
    assert results["suno_like"]["brick16_score"] > results["human_like"]["brick16_score"]
    assert results["suno_like"]["haze_score"] > results["human_like"]["haze_score"]
    print("TESTS PASS")


if __name__ == "__main__":
    main()
