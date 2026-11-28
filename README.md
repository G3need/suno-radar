# Suno Radar v0.1

Open-source spectral forensics for AI-music provenance. Feed it a track, get a
heuristic report on the classic Suno-class tells, with raw numbers as evidence.

**Quickstart guide:** A worked report walkthrough and what each metric actually means are in the [Suno Radar Quickstart Pack](https://geneed.gumroad.com/l/suno-radar-quickstart).

## Why this exists (landscape, researched 2026-10-25)

Detector art already exists — research before building, always:
- **Deezer**: industry-grade in-house detection (~44% of daily uploads flagged),
  closed — no product/API for labels or indie distributors.
- **lofcz/ai-music-detector**: open ML detector (Suno ≤5 / Udio ≤1.5, ~99.9%
  accuracy on SONICS+FMA held-out set), ONNX, probability output.
- **Afchar et al., ISMIR 2025** (arXiv:2506.19108): the "fakeprint" method —
  vocoder deconvolution artifacts are deterministic per stride configuration.
- **Platform policies** (Apple Transparency Tags, Spotify/YouTube labeling)
  create demand for *independent, evidence-bearing verification*.

Suno Radar's niche — stated honestly, NOT "first detector":
1. **Evidence-bearing reports**: spectrograms, per-band dB numbers, reproducible
   JSON — built for human review workflows (distributors, labels, engineers),
   not just a probability score.
2. **Mastering-robustness research**: built on real producer-side before/after
   mastering pairs — the vantage of someone who spent six months defeating
   these tells from inside, not only detecting them.
3. CPU-only heuristics that complement, not replace, ML detectors like the above.

## Why producer-side vantage matters

The authors spent months mastering real Suno sources to commercial grade
(BWE welds, HF tapers, noise shaping) — defeating these tells from inside.
Detection that survives mastering is the hard problem; this codebase starts
from the producer's perspective on what mastering does to generator
fingerprints, not only the detector's perspective on what remains.

## Honest limits (v0.1)

- Heuristic scores, not ML. False positives on naturally HF-poor mixes
  (quiet ambient, acoustic) — read the raw numbers, not just the verdict.
- Mastering shifts everything: a well-restored Suno track scores "human"
  on the brickwall metric. That is the roadmap problem (v0.4), not a bug
  to hide.

## Roadmap

- v0.2: checkerboard peak-pattern detector, batch dir scan, HTML evidence
  report with spectrogram crops.
- v0.3: per-tool fingerprints (Suno generations, Udio, Mureka) from
  curated reference sets.
- v0.4: mastering-robust scoring (train on before/after mastering pairs).

## Usage

    pip install numpy scipy soundfile   # soundfile optional: enables FLAC/OGG/MP3
    PYTHONPATH=. python -m suno_radar.scan path/to/track.flac
    PYTHONPATH=. python -m suno_radar.scan path/to/album_folder/   # batch mode

## Evidence gallery

Raw generator source — 16 kHz ceiling + flat 8-16 kHz noise block
(haze flatness 0.53, brick depth ~-33 dB):

![raw](docs/demo_raw_suno.png)

After commercial mastering — air band restored, haze dispersed
(haze flatness 0.07):

![mastered](docs/demo_mastered.png)

## Tests

    PYTHONPATH=. python tests/test_features.py
