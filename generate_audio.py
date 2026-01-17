#!/usr/bin/env python3
import argparse
import copy
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from pydub import AudioSegment


def get_device():
    if torch.backends.mps.is_available():
        return "mps", torch.float32, "sdpa"
    elif torch.cuda.is_available():
        return "cuda", torch.bfloat16, "flash_attention_2"
    return "cpu", torch.float32, "sdpa"


def download_model(model_id: str, cache_dir: Path) -> Path:
    local_path = cache_dir / model_id.replace("/", "--")
    if not local_path.exists():
        print(f"Downloading model {model_id}...")
        snapshot_download(model_id, local_dir=str(local_path))
    return local_path


def download_voice(cache_dir: Path, voice_name: str = "en-Emma_woman") -> Path:
    import urllib.request

    voices_dir = cache_dir / "voices"
    voices_dir.mkdir(parents=True, exist_ok=True)

    voice_file = voices_dir / f"{voice_name}.pt"
    if not voice_file.exists():
        print(f"Downloading voice: {voice_name}...")
        url = f"https://raw.githubusercontent.com/microsoft/VibeVoice/main/demo/voices/streaming_model/{voice_name}.pt"
        urllib.request.urlretrieve(url, voice_file)
    return voice_file


def generate_audio(text: str, output_path: str, model_path: Path, voice_path: Path):
    from vibevoice import (
        VibeVoiceStreamingForConditionalGenerationInference,
        VibeVoiceStreamingProcessor,
    )

    device, dtype, attn_impl = get_device()
    print(f"Using device: {device} (dtype: {dtype})")

    print("Loading processor and model...")
    processor = VibeVoiceStreamingProcessor.from_pretrained(str(model_path))
    model = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
        str(model_path),
        torch_dtype=dtype,
        attn_implementation=attn_impl,
    ).to(device)

    print("Loading voice embeddings...")
    speaker_emb = torch.load(str(voice_path), map_location=device, weights_only=False)

    print("Processing input...")
    inputs = processor.process_input_with_cached_prompt(
        text=text,
        cached_prompt=speaker_emb,
    )

    def to_tensor(v):
        if isinstance(v, torch.Tensor):
            return v.to(device)
        if isinstance(v, list) and v:
            return torch.tensor(v, device=device)
        return v

    inputs = {k: to_tensor(v) for k, v in inputs.items()}

    model.ddpm_inference_steps = 5

    print("Generating audio...")
    start_time = time.time()

    with torch.no_grad():
        output = model.generate(
            **inputs,
            cfg_scale=1.5,
            tokenizer=processor.tokenizer,
            all_prefilled_outputs=copy.deepcopy(speaker_emb),
        )

    generation_time = time.time() - start_time

    wav_path = output_path.replace(".mp3", ".wav") if output_path.endswith(".mp3") else output_path + ".wav"

    audio = output.speech_outputs
    if isinstance(audio, list) and audio:
        audio = audio[0]
    processor.save_audio(audio, wav_path)

    if output_path.endswith(".mp3"):
        print("Converting to MP3...")
        audio = AudioSegment.from_wav(wav_path)
        audio.export(output_path, format="mp3")
        Path(wav_path).unlink()

    print(f"Audio saved to: {output_path}")
    print(f"Generation time: {generation_time:.2f}s")


def read_markdown(file_path: Path) -> str:
    import re

    text = file_path.read_text()

    # Strip common markdown syntax for cleaner TTS
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)  # headers
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)  # bold
    text = re.sub(r"\*(.+?)\*", r"\1", text)  # italic
    text = re.sub(r"`{1,3}[^`]*`{1,3}", "", text)  # code blocks/inline
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)  # links
    text = re.sub(r"^[-*+]\s+", "", text, flags=re.MULTILINE)  # list items
    text = re.sub(r"^\d+\.\s+", "", text, flags=re.MULTILINE)  # numbered lists
    text = re.sub(r"^>\s+", "", text, flags=re.MULTILINE)  # blockquotes
    text = re.sub(r"\n{3,}", "\n\n", text)  # collapse multiple newlines

    return text.strip()


def main():
    parser = argparse.ArgumentParser(description="Generate audio from markdown using VibeVoice")
    parser.add_argument("input", help="Markdown file to convert to speech")
    parser.add_argument("output", help="Output file path (e.g., output.mp3)")
    parser.add_argument("--cache-dir", default=".cache", help="Directory for model cache")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: File not found: {input_path}")
        return

    text = read_markdown(input_path)
    print(f"Read {len(text)} characters from {input_path}")

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    model_path = download_model("microsoft/VibeVoice-Realtime-0.5B", cache_dir)
    voice_path = download_voice(cache_dir)

    generate_audio(text, args.output, model_path, voice_path)


if __name__ == "__main__":
    main()
