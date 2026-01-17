import copy
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from pydub import AudioSegment


def _get_device():
    if torch.backends.mps.is_available():
        return "mps", torch.float32, "sdpa"
    elif torch.cuda.is_available():
        return "cuda", torch.bfloat16, "flash_attention_2"
    return "cpu", torch.float32, "sdpa"


def _download_model(model_id: str, cache_dir: Path) -> Path:
    local_path = cache_dir / model_id.replace("/", "--")
    if not local_path.exists():
        print(f"Downloading model {model_id}...")
        snapshot_download(model_id, local_dir=str(local_path))
    return local_path


def _download_voice(cache_dir: Path, voice_name: str) -> Path:
    import urllib.request

    voices_dir = cache_dir / "voices"
    voices_dir.mkdir(parents=True, exist_ok=True)

    voice_file = voices_dir / f"{voice_name}.pt"
    if not voice_file.exists():
        print(f"Downloading voice: {voice_name}...")
        url = f"https://raw.githubusercontent.com/microsoft/VibeVoice/main/demo/voices/streaming_model/{voice_name}.pt"
        urllib.request.urlretrieve(url, voice_file)
    return voice_file


class VibeVoiceTTS:
    """TTS backend using Microsoft's VibeVoice model."""

    name = "vibevoice"

    def __init__(
        self,
        voice: str = "en-Emma_woman",
        cache_dir: str | Path = ".cache",
        model_id: str = "microsoft/VibeVoice-Realtime-0.5B",
    ):
        self._voice = voice
        self._cache_dir = Path(cache_dir)
        self._model_id = model_id
        self._cache_dir.mkdir(parents=True, exist_ok=True)

        self._model = None
        self._processor = None
        self._speaker_emb = None
        self._device = None

    def _load_model(self):
        if self._model is not None:
            return

        from vibevoice import (
            VibeVoiceStreamingForConditionalGenerationInference,
            VibeVoiceStreamingProcessor,
        )

        model_path = _download_model(self._model_id, self._cache_dir)
        voice_path = _download_voice(self._cache_dir, self._voice)

        self._device, dtype, attn_impl = _get_device()
        print(f"Using device: {self._device} (dtype: {dtype})")

        print("Loading processor and model...")
        self._processor = VibeVoiceStreamingProcessor.from_pretrained(str(model_path))
        self._model = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
            str(model_path),
            torch_dtype=dtype,
            attn_implementation=attn_impl,
        ).to(self._device)

        print("Loading voice embeddings...")
        self._speaker_emb = torch.load(str(voice_path), map_location=self._device, weights_only=False)

    def generate(self, text: str, output_path: str | Path) -> None:
        """Generate audio from text and save to output_path."""
        self._load_model()

        output_path = Path(output_path)

        print("Processing input...")
        inputs = self._processor.process_input_with_cached_prompt(
            text=text,
            cached_prompt=self._speaker_emb,
        )

        def to_tensor(v):
            if isinstance(v, torch.Tensor):
                return v.to(self._device)
            if isinstance(v, list) and v:
                return torch.tensor(v, device=self._device)
            return v

        inputs = {k: to_tensor(v) for k, v in inputs.items()}
        self._model.ddpm_inference_steps = 5

        print("Generating audio...")
        start_time = time.time()

        with torch.no_grad():
            output = self._model.generate(
                **inputs,
                cfg_scale=1.5,
                tokenizer=self._processor.tokenizer,
                all_prefilled_outputs=copy.deepcopy(self._speaker_emb),
            )

        generation_time = time.time() - start_time

        audio = output.speech_outputs
        if isinstance(audio, list) and audio:
            audio = audio[0]

        if output_path.suffix == ".mp3":
            wav_path = output_path.with_suffix(".wav")
            self._processor.save_audio(audio, str(wav_path))
            print("Converting to MP3...")
            audio_segment = AudioSegment.from_wav(str(wav_path))
            audio_segment.export(str(output_path), format="mp3")
            wav_path.unlink()
        else:
            self._processor.save_audio(audio, str(output_path))

        print(f"Audio saved to: {output_path}")
        print(f"Generation time: {generation_time:.2f}s")
