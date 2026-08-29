from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import requests
from pydantic import BaseModel

from .config import BrainAudioConfig, load_brain_config


class AudioTranscriptionResult(BaseModel):
    provider: str
    model: str
    text: str


class AudioProcessor:
    def __init__(self, config: BrainAudioConfig | None = None):
        cfg = config or load_brain_config().audio
        self.config = cfg

    def transcribe_file(self, file_path: str, provider: str | None = None) -> AudioTranscriptionResult:
        backend = (provider or self.config.stt_backend or "auto").strip().lower()
        if backend in {"disabled", "none"}:
            raise RuntimeError("Speech-to-text is disabled.")

        if backend in {"auto", "groq"}:
            try:
                return self._transcribe_with_groq(file_path)
            except Exception:
                if backend == "groq":
                    raise

        if backend in {"auto", "local", "whisper"}:
            return self._transcribe_with_whisper_cli(file_path)

        raise RuntimeError(f"Unsupported STT backend: {backend}")

    def transcribe_bytes(self, audio_bytes: bytes, suffix: str = ".wav", provider: str | None = None) -> AudioTranscriptionResult:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
            handle.write(audio_bytes)
            temp_path = handle.name
        try:
            return self.transcribe_file(temp_path, provider=provider)
        finally:
            try:
                os.remove(temp_path)
            except OSError:
                pass

    def _transcribe_with_groq(self, file_path: str) -> AudioTranscriptionResult:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not configured.")
        url = os.getenv("GROQ_AUDIO_TRANSCRIBE_URL", "https://api.groq.com/openai/v1/audio/transcriptions")
        model = self.config.stt_model
        with open(file_path, "rb") as audio_file:
            response = requests.post(
                url,
                headers={"Authorization": f"Bearer {api_key}"},
                data={"model": model, "response_format": "json", "temperature": "0"},
                files={"file": (Path(file_path).name, audio_file)},
                timeout=120,
            )
        response.raise_for_status()
        payload = response.json()
        text = payload.get("text") or payload.get("transcript") or ""
        if not text.strip():
            raise RuntimeError("Groq transcription returned no text.")
        return AudioTranscriptionResult(provider="groq", model=model, text=text.strip())

    def _transcribe_with_whisper_cli(self, file_path: str) -> AudioTranscriptionResult:
        command_name = os.getenv("WHISPER_COMMAND", "whisper")
        if shutil.which(command_name) is None:
            raise RuntimeError("Whisper CLI is not installed or not on PATH.")
        model = self.config.local_stt_model
        with tempfile.TemporaryDirectory() as tmpdir:
            cmd = [
                command_name,
                file_path,
                "--model",
                model,
                "--output_format",
                "json",
                "--output_dir",
                tmpdir,
            ]
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            output_path = Path(tmpdir) / f"{Path(file_path).stem}.json"
            payload = json.loads(output_path.read_text(encoding="utf-8"))
        text = (payload.get("text") or "").strip()
        if not text:
            raise RuntimeError("Local Whisper transcription returned no text.")
        return AudioTranscriptionResult(provider="local-whisper", model=model, text=text)
