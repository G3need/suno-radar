"""Suno Radar v0.1 — spectral forensics for AI-music provenance.

Heuristic engine for classic Suno-class tells:
  - 16 kHz brickwall (generator sample-rate ceiling)
  - 8-16 kHz haze (flat high-band noise block)
CPU-only, NumPy/SciPy. ponytail: heuristic scores, not ML — upgrade path is
per-tool fingerprint embeddings (README roadmap v0.3).
"""
import numpy as np

try:
    import soundfile as sf
    _HAVE_SF = True
except ImportError:
    _HAVE_SF = False
    from scipy.io import wavfile as _wav


def load_audio(path):
    """Load mono float audio + sample rate. WAV natively; FLAC/OGG/MP3 via soundfile."""
    if _HAVE_SF:
        data, sr = sf.read(path, always_2d=True)
        data = data.astype(np.float64)
        peak = np.max(np.abs(data)) or 1.0
        data = data / peak
    else:
        sr, data = _wav.read(path)
        data = data.astype(np.float64)
        if data.ndim == 1:
            data = data[:, None]
        data /= max(1.0, np.max(np.abs(data)))
    if data.shape[1] > 1:
        data = data.mean(axis=1, keepdims=True)
    return data[:, 0], int(sr)


def spectral_profile(x, sr, n_fft=8192):
    from scipy.signal import stft
    f, _, Z = stft(x, fs=sr, nperseg=n_fft, noverlap=n_fft // 2)
    return f, np.abs(Z) ** 2


def _band_energy(P, f, lo, hi):
    m = (f >= lo) & (f < hi)
    if not m.any():
        return None
    return float(P[m].mean())


def _band_flatness(P, f, lo, hi):
    """Mean spectral flatness in a band. 0 = tonal, 1 = pure noise."""
    m = (f >= lo) & (f < hi)
    if not m.any():
        return None
    Pb = P[m] + 1e-20
    return float(np.exp(np.mean(np.log(Pb))) / np.mean(Pb))


def analyze(path):
    x, sr = load_audio(path)
    f, P = spectral_profile(x, sr)
    nyq = sr / 2.0

    # Tell 1: 16 kHz brickwall. Depth in dB of the >16k zone vs the 12-16k air band.
    air = _band_energy(P, f, 12000, 16000) or 1e-20
    above16 = _band_energy(P, f, 16000, min(20000, nyq - 100))
    if above16 is None:
        brick16_db = None
        brick_score = 0.0
    else:
        brick16_db = 10 * np.log10((above16 + 1e-20) / (air + 1e-20))
        # -12 dB -> 0.0, -48 dB or below -> 1.0
        brick_score = float(np.clip((-brick16_db - 12) / 36.0, 0.0, 1.0))

    # Tell 2: 8-16 kHz haze. Flat noise block vs tonal harmonic content.
    haze = _band_flatness(P, f, 8000, 16000)
    haze_score = 0.0 if haze is None else float(np.clip((haze - 0.08) / 0.30, 0.0, 1.0))

    ai_likeness = 0.6 * brick_score + 0.4 * haze_score
    verdict = ("classic Suno-class tells" if ai_likeness > 0.55 else
               "mixed / possibly cleaned or mastered" if ai_likeness > 0.25 else
               "no classic tells (v0.1 heuristics)")

    return {
        "file": str(path),
        "sample_rate": sr,
        "brick16_db": None if brick16_db is None else round(float(brick16_db), 2),
        "brick16_score": round(brick_score, 3),
        "haze_8_16k_flatness": None if haze is None else round(haze, 4),
        "haze_score": round(haze_score, 3),
        "ai_likeness": round(ai_likeness, 3),
        "verdict": verdict,
        "caveat": "v0.1 heuristics; mastering shifts fingerprints — read raw numbers",
    }
