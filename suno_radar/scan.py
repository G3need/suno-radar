"""CLI: PYTHONPATH=. python -m suno_radar.scan <audio-file>"""
import argparse
import json

from .features import analyze


def main():
    ap = argparse.ArgumentParser(prog="suno-radar",
                                 description="Spectral forensics for AI-music provenance")
    ap.add_argument("audio", help="WAV/FLAC/OGG/MP3 file to scan")
    args = ap.parse_args()
    print(json.dumps(analyze(args.audio), indent=2))


if __name__ == "__main__":
    main()
