from __future__ import annotations

import io
import logging
import os
import shutil
import subprocess
import threading
import time
import wave
from dataclasses import dataclass, field
from typing import Any

from llm.brain.runtime import BrainChatInput, BrainConnectorRegistration

logger = logging.getLogger(__name__)

try:
    import sounddevice as sd
except Exception:
    sd = None

try:
    import webrtcvad
except Exception:
    webrtcvad = None

try:
    import pvporcupine
except Exception:
    pvporcupine = None

try:
    import pystray
except Exception:
    pystray = None

try:
    from PIL import Image, ImageDraw
except Exception:
    Image = None
    ImageDraw = None


@dataclass
class CaptureSession:
    trigger: str
    frames: list[bytes] = field(default_factory=list)
    elapsed_ms: int = 0
    silence_ms: int = 0
    heard_speech: bool = False


class DesktopDaemon:
    def __init__(self, runtime):
        self.runtime = runtime
        self.config = runtime.config.desktop
        self.audio_config = runtime.config.audio
        self.identity = runtime.config.identity
        self.deployment = runtime.config.deployment
        self.stop_event = threading.Event()
        self.listen_request = threading.Event()
        self.listener_thread: threading.Thread | None = None
        self.tray_thread: threading.Thread | None = None
        self.tray_icon = None
        self._capture_session: CaptureSession | None = None
        self._capture_lock = threading.Lock()
        self._processing_lock = threading.Lock()
        self._started = False
        self._last_error: str | None = None
        self._last_wake_at: float | None = None
        self._last_transcript: str | None = None
        self._last_response: str | None = None
        self._last_transcript_at: float | None = None
        self._last_response_at: float | None = None
        self._wake_ready = False
        self._active_sample_rate = self.config.sample_rate
        self._active_frame_ms = self.config.frame_ms

    def start(self) -> None:
        if self._started:
            return

        self.stop_event.clear()
        if self.config.auto_register_connector:
            self._register_connector()

        if self.config.mic_enabled:
            self.listener_thread = threading.Thread(target=self._microphone_loop, name="desktop-daemon-listener", daemon=True)
            self.listener_thread.start()

        if self.config.tray_enabled:
            self.tray_thread = threading.Thread(target=self._run_tray, name="desktop-daemon-tray", daemon=True)
            self.tray_thread.start()

        self._started = True
        logger.info("Desktop daemon started")

    def stop(self) -> None:
        self.stop_event.set()
        if self.tray_icon is not None:
            try:
                self.tray_icon.stop()
            except Exception:
                pass
        current = threading.current_thread()
        if self.listener_thread and self.listener_thread.is_alive() and self.listener_thread is not current:
            self.listener_thread.join(timeout=5)
        if self.tray_thread and self.tray_thread.is_alive() and self.tray_thread is not current:
            self.tray_thread.join(timeout=5)
        self._started = False
        logger.info("Desktop daemon stopped")

    def is_alive(self) -> bool:
        return bool(
            self._started
            and (
                (self.listener_thread is not None and self.listener_thread.is_alive())
                or (self.tray_thread is not None and self.tray_thread.is_alive())
                or not self.config.mic_enabled
            )
        )

    def trigger_listen(self) -> dict[str, Any]:
        self.listen_request.set()
        return self.status_snapshot()

    def status_snapshot(self) -> dict[str, Any]:
        return {
            "enabled": self.config.enabled,
            "started": self._started,
            "alive": self.is_alive(),
            "mic_enabled": self.config.mic_enabled,
            "tray_enabled": self.config.tray_enabled,
            "voice_reply_enabled": self.config.voice_reply_enabled,
            "always_listen": self.config.always_listen,
            "wake_word_enabled": self.audio_config.wake_word_enabled,
            "wake_word_ready": self._wake_ready,
            "wake_word_keywords": self.config.wake_word_keywords,
            "last_wake_at": self._last_wake_at,
            "last_transcript": self._last_transcript,
            "last_transcript_at": self._last_transcript_at,
            "last_response": self._last_response,
            "last_response_at": self._last_response_at,
            "last_error": self._last_error,
        }

    def _register_connector(self) -> None:
        capabilities = ["microphone", "local_actions"]
        if self.audio_config.wake_word_enabled:
            capabilities.append("wake_word")
        if self.config.voice_reply_enabled:
            capabilities.append("tts")
        if self.config.tray_enabled:
            capabilities.append("tray")
        try:
            self.runtime.register_connector(
                BrainConnectorRegistration(
                    connector_id=f"{self.config.connector_id}:{self.deployment.node_id}",
                    name=f"{self.identity.assistant_name} Desktop",
                    kind="desktop",
                    capabilities=capabilities,
                    metadata={
                        "node_id": self.deployment.node_id,
                        "node_role": self.deployment.node_role,
                    },
                )
            )
        except Exception as exc:
            logger.error("Desktop connector registration failed: %s", exc)

    def _microphone_loop(self) -> None:
        if sd is None:
            self._last_error = "sounddevice is not installed."
            logger.error(self._last_error)
            return

        detector = self._build_wake_detector()
        frame_length = detector.frame_length if detector is not None else max(160, int(self.config.sample_rate * self.config.frame_ms / 1000))
        sample_rate = detector.sample_rate if detector is not None else self.config.sample_rate
        self._active_sample_rate = sample_rate
        self._active_frame_ms = max(1, int(round((frame_length / sample_rate) * 1000)))
        vad = self._build_vad(frame_length, sample_rate)

        try:
            device = self._resolve_input_device()
            stream_kwargs = {
                "samplerate": sample_rate,
                "blocksize": frame_length,
                "dtype": "int16",
                "channels": 1,
            }
            if device is not None:
                stream_kwargs["device"] = device
            with sd.RawInputStream(**stream_kwargs) as stream:
                while not self.stop_event.is_set():
                    audio_frame, overflowed = stream.read(frame_length)
                    frame = bytes(audio_frame)
                    if overflowed:
                        logger.debug("Desktop daemon audio overflow detected")
                    self._process_audio_frame(frame, detector, vad)
        except Exception as exc:
            self._last_error = f"Microphone loop failed: {exc}"
            logger.error(self._last_error, exc_info=True)
        finally:
            if detector is not None:
                try:
                    detector.delete()
                except Exception:
                    pass

    def _process_audio_frame(self, frame: bytes, detector, vad) -> None:
        if self.listen_request.is_set():
            self.listen_request.clear()
            self._begin_capture("manual")

        with self._capture_lock:
            if self._capture_session is None:
                if self.config.always_listen:
                    self._begin_capture("always_listen")
                elif self._wake_detected(frame, detector):
                    self._begin_capture("wake_word")
                else:
                    return

            session = self._capture_session
            if session is None:
                return

            session.frames.append(frame)
            session.elapsed_ms += self._active_frame_ms

            speaking = self._is_speech(frame, vad)
            if speaking:
                session.heard_speech = True
                session.silence_ms = 0
            elif session.heard_speech:
                session.silence_ms += self._active_frame_ms

            if not session.heard_speech and session.elapsed_ms >= self.config.speech_start_timeout_ms:
                logger.debug("Desktop daemon capture timed out waiting for speech")
                self._capture_session = None
                return

            if session.heard_speech and session.silence_ms >= self.config.silence_timeout_ms:
                audio_pcm = b"".join(session.frames)
                trigger = session.trigger
                self._capture_session = None
                self._dispatch_utterance(audio_pcm, trigger)
                return

            if session.elapsed_ms >= int(self.config.max_record_seconds * 1000):
                audio_pcm = b"".join(session.frames)
                trigger = session.trigger
                self._capture_session = None
                self._dispatch_utterance(audio_pcm, trigger)

    def _begin_capture(self, trigger: str) -> None:
        self._capture_session = CaptureSession(trigger=trigger)
        self._last_wake_at = time.time()
        logger.info("Desktop daemon listening triggered by %s", trigger)

    def _dispatch_utterance(self, audio_pcm: bytes, trigger: str) -> None:
        if not audio_pcm.strip(b"\x00"):
            return
        worker = threading.Thread(
            target=self._handle_utterance,
            args=(audio_pcm, trigger),
            name="desktop-daemon-worker",
            daemon=True,
        )
        worker.start()

    def _handle_utterance(self, audio_pcm: bytes, trigger: str) -> None:
        if not self._processing_lock.acquire(blocking=False):
            logger.info("Desktop daemon ignored utterance because another one is already processing")
            return
        try:
            wav_bytes = self._pcm_to_wav(audio_pcm)
            transcription = self.runtime.audio_processor.transcribe_bytes(wav_bytes, suffix=".wav")
            text = transcription.text.strip()
            if not text:
                return

            self._last_transcript = text
            self._last_transcript_at = time.time()
            if self.config.announce_transcripts:
                logger.info("Desktop transcript (%s): %s", trigger, text)

            result = self.runtime.chat(
                BrainChatInput(
                    message=text,
                    username=self.identity.owner_name,
                    thread_id=f"desktop:{self.deployment.node_id}",
                    user_id=self.deployment.node_id,
                    platform="desktop-voice",
                    model_role=self.config.model_role,
                    connector_id=f"{self.config.connector_id}:{self.deployment.node_id}",
                    system_prompt=(
                        "The user is speaking through the live desktop microphone. "
                        "Reply like a spoken assistant: concise, natural, and action-oriented."
                    ),
                )
            )
            self._last_response = result.response
            self._last_response_at = time.time()
            if self.config.voice_reply_enabled and result.response:
                self._speak_text(result.response)
        except Exception as exc:
            self._last_error = f"Voice interaction failed: {exc}"
            logger.error(self._last_error, exc_info=True)
        finally:
            self._processing_lock.release()

    def _pcm_to_wav(self, audio_pcm: bytes) -> bytes:
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(self._active_sample_rate)
            wav_file.writeframes(audio_pcm)
        return buffer.getvalue()

    def _build_vad(self, frame_length: int, sample_rate: int):
        if webrtcvad is None:
            return None
        frame_ms = int(round((frame_length / sample_rate) * 1000))
        if frame_ms not in {10, 20, 30}:
            return None
        try:
            mode = max(0, min(self.config.vad_mode, 3))
            detector = webrtcvad.Vad(mode)
            return detector
        except Exception:
            return None

    def _build_wake_detector(self):
        if not self.audio_config.wake_word_enabled:
            self._wake_ready = False
            return None
        if pvporcupine is None:
            self._last_error = "Wake word requested but pvporcupine is not installed."
            return None

        access_key = self._env("PORCUPINE_ACCESS_KEY")
        if not access_key:
            self._last_error = "Wake word requested but PORCUPINE_ACCESS_KEY is missing."
            logger.warning(self._last_error)
            return None

        try:
            sensitivities = [self.config.wake_word_sensitivity] * len(self.config.wake_word_keywords)
            detector = pvporcupine.create(
                access_key=access_key,
                keywords=self.config.wake_word_keywords,
                sensitivities=sensitivities,
            )
            self._wake_ready = True
            return detector
        except Exception as exc:
            self._wake_ready = False
            self._last_error = f"Wake detector init failed: {exc}"
            logger.error(self._last_error)
            return None

    def _wake_detected(self, frame: bytes, detector) -> bool:
        if detector is None:
            return False
        try:
            keyword_index = detector.process(self._pcm_frame_to_ints(frame))
            if keyword_index >= 0:
                keyword = self.config.wake_word_keywords[keyword_index]
                logger.info("Wake word detected: %s", keyword)
                return True
        except Exception as exc:
            self._last_error = f"Wake detection failed: {exc}"
            logger.error(self._last_error)
        return False

    def _is_speech(self, frame: bytes, vad) -> bool:
        if vad is not None:
            try:
                return bool(vad.is_speech(frame, self.config.sample_rate))
            except Exception:
                pass
        return self._energy_is_speech(frame)

    def _energy_is_speech(self, frame: bytes, threshold: float = 700.0) -> bool:
        total = 0
        count = 0
        for index in range(0, len(frame), 2):
            sample = int.from_bytes(frame[index:index + 2], byteorder="little", signed=True)
            total += abs(sample)
            count += 1
        if count == 0:
            return False
        return (total / count) >= threshold

    def _pcm_frame_to_ints(self, frame: bytes) -> list[int]:
        return [
            int.from_bytes(frame[index:index + 2], byteorder="little", signed=True)
            for index in range(0, len(frame), 2)
        ]

    def _resolve_input_device(self):
        if not self.config.input_device:
            return None
        try:
            return int(self.config.input_device)
        except ValueError:
            return self.config.input_device

    def _speak_text(self, text: str) -> None:
        text = text.strip()
        if not text:
            return

        if self.audio_config.tts_command:
            self._run_shell_speech(self.audio_config.tts_command, text)
            return

        if shutil.which("say"):
            subprocess.Popen(["say", text])
            return
        if shutil.which("spd-say"):
            subprocess.Popen(["spd-say", text])
            return
        if shutil.which("espeak"):
            subprocess.Popen(["espeak", text])
            return
        if shutil.which("piper") and self.audio_config.tts_model_path:
            self._run_piper(text)
            return

        logger.info("No TTS backend available for desktop replies")

    def _run_shell_speech(self, command_template: str, text: str) -> None:
        try:
            command = command_template.format(text=text)
            subprocess.Popen(command, shell=True)
        except Exception as exc:
            logger.error("Custom TTS command failed: %s", exc)

    def _run_piper(self, text: str) -> None:
        model_path = self.audio_config.tts_model_path
        if not model_path:
            return
        player = None
        for candidate in ("aplay", "ffplay"):
            if shutil.which(candidate):
                player = candidate
                break
        if player is None:
            logger.info("Piper is available but no audio player command was found")
            return
        try:
            synth = subprocess.Popen(
                ["piper", "--model", model_path, "--output-raw"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            play_cmd = [player]
            if player == "ffplay":
                play_cmd = ["ffplay", "-nodisp", "-autoexit", "-f", "s16le", "-ar", str(self._active_sample_rate), "-ac", "1", "-"]
            elif player == "aplay":
                play_cmd = [player, "-r", str(self._active_sample_rate), "-f", "S16_LE", "-c", "1"]
            play = subprocess.Popen(play_cmd, stdin=synth.stdout, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if synth.stdin is not None:
                synth.stdin.write(text.encode("utf-8"))
                synth.stdin.close()
            if synth.stdout is not None:
                synth.stdout.close()
            play.wait(timeout=60)
        except Exception as exc:
            logger.error("Piper TTS failed: %s", exc)

    def _run_tray(self) -> None:
        if pystray is None or Image is None or ImageDraw is None:
            logger.info("Tray support unavailable because pystray/Pillow is not installed")
            return
        try:
            icon = pystray.Icon(
                "sunday-desktop",
                self._build_tray_icon(),
                f"{self.identity.assistant_name} Desktop",
                menu=pystray.Menu(
                    pystray.MenuItem("Listen Now", lambda icon, item: self.trigger_listen()),
                    pystray.MenuItem("Open Brain Status", lambda icon, item: self._open_status_page()),
                    pystray.MenuItem("Toggle Voice Reply", lambda icon, item: self._toggle_voice_reply()),
                    pystray.MenuItem("Quit", lambda icon, item: self.stop()),
                ),
            )
            self.tray_icon = icon
            icon.run()
        except Exception as exc:
            self._last_error = f"Tray startup failed: {exc}"
            logger.error(self._last_error)

    def _build_tray_icon(self):
        image = Image.new("RGB", (64, 64), color=(18, 20, 30))
        draw = ImageDraw.Draw(image)
        draw.ellipse((8, 8, 56, 56), fill=(245, 186, 46))
        draw.ellipse((18, 18, 46, 46), fill=(18, 20, 30))
        draw.rectangle((28, 8, 36, 56), fill=(245, 186, 46))
        draw.rectangle((8, 28, 56, 36), fill=(245, 186, 46))
        return image

    def _open_status_page(self) -> None:
        url = f"http://{self.deployment.host}:{self.deployment.port}/brain/status"
        self.runtime.action_executor.open_url(url)

    def _toggle_voice_reply(self) -> None:
        self.config.voice_reply_enabled = not self.config.voice_reply_enabled

    def _env(self, name: str) -> str | None:
        value = os.getenv(name)
        return value.strip() if value else None
