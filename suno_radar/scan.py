"""CLI: python -m suno_radar.scan <audio-or-dir> [...]"""
import argparse
import json
import os
import sys

from .features import analyze

AUDIO_EXTS = {".wav", ".flac", ".ogg", ".mp3", ".m4a", ".aiff"}


def iter_audio(paths):
    for p in paths:
        if os.path.isdir(p):
            for root, _, files in os.walk(p):
                for fn in sorted(files):
                    if os.path.splitext(fn)[1].lower() in AUDIO_EXTS:
                        yield os.path.join(root, fn)
        else:
            yield p


def main():
    ap = argparse.ArgumentParser(prog="suno-radar",
                                 description="Spectral forensics for AI-music provenance")
    ap.add_argument("audio", nargs="+", help="WAV/FLAC/OGG/MP3 file(s) or directories")
    ap.add_argument("--json", action="store_true", help="force JSON array output")
    args = ap.parse_args()

    results = []
    for path in iter_audio(args.audio):
        try:
            results.append(analyze(path))
        except Exception as e:  # keep scanning; report per-file failures
            results.append({"file": str(path), "error": repr(e)})

    if len(results) == 1 and not args.json:
        print(json.dumps(results[0], indent=2))
        return 0

    print(json.dumps(results, indent=2))
    scored = [r["ai_likeness"] for r in results if "ai_likeness" in r]
    if scored:
        print(f"\n{len(scored)} scanned | mean ai_likeness {sum(scored)/len(scored):.3f} "
              f"| flagged(>0.55) {sum(1 for s in scored if s > 0.55)}",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
