{ pkgs, lib, config, inputs, ... }:

{
  packages = [
    pkgs.git
    pkgs.ffmpeg
  ];

  languages.python = {
    enable = true;
    version = "3.11";
    venv.enable = true;
    venv.requirements = ''
      torch
      torchaudio
      transformers
      huggingface_hub
      soundfile
      pydub
      accelerate
      safetensors
      vibevoice @ git+https://github.com/microsoft/VibeVoice.git
    '';
  };

  scripts.generate-audio.exec = ''
    python generate_audio.py "$@"
  '';

  enterShell = ''
    echo "Podcast RSS dev environment"
    echo "Run: generate-audio input.md output.mp3"
  '';
}
