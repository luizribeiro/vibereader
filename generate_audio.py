#!/usr/bin/env python3
import argparse
from pathlib import Path

from vibereader import VibeVoiceTTS, strip_markdown


def main():
    parser = argparse.ArgumentParser(description="Generate audio from markdown using VibeVoice")
    parser.add_argument("input", help="Markdown file to convert to speech")
    parser.add_argument("output", help="Output file path (e.g., output.mp3)")
    parser.add_argument("--cache-dir", default=".cache", help="Directory for model cache")
    parser.add_argument("--voice", default="en-Emma_woman", help="Voice to use")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: File not found: {input_path}")
        return

    text = strip_markdown(input_path.read_text())
    print(f"Read {len(text)} characters from {input_path}")

    tts = VibeVoiceTTS(voice=args.voice, cache_dir=args.cache_dir)
    tts.generate(text, args.output)


if __name__ == "__main__":
    main()
