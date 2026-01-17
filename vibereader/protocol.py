from pathlib import Path
from typing import Protocol


class TTS(Protocol):
    """Protocol that all TTS backends must implement."""

    name: str

    def generate(self, text: str, output_path: str | Path) -> None:
        """Generate audio from text and save to output_path.

        Output format is inferred from file extension (.mp3, .wav, etc.).
        """
        ...
