# VibeReader

Text-to-speech for markdown files.

## Quick Start

```bash
python generate_audio.py document.md output.mp3
```

Options:
- `--voice` - Voice to use (default: `en-Emma_woman`)
- `--cache-dir` - Directory for model cache (default: `.cache`)

## Library Usage

```python
from vibereader import VibeVoiceTTS, strip_markdown

# Generate audio from text
tts = VibeVoiceTTS(voice="en-Emma_woman")
tts.generate("Hello world", "output.mp3")

# With markdown preprocessing
text = strip_markdown(Path("document.md").read_text())
tts.generate(text, "output.mp3")
```

## Custom TTS Backends

The library uses a simple protocol for TTS backends:

```python
from vibereader import TTS

class MyCustomTTS:
    name = "custom"

    def __init__(self, ...):
        # Your configuration
        pass

    def generate(self, text: str, output_path: str | Path) -> None:
        # Generate audio and save to output_path
        # Output format is inferred from file extension
        pass
```

Any class with a `name` attribute and `generate()` method satisfying this signature is a valid backend.

## Requirements

- torch
- huggingface_hub
- pydub
- vibevoice
