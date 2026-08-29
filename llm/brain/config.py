from __future__ import annotations

import json
import os
import platform
from functools import lru_cache
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_config_path() -> Path:
    return repo_root() / "llm" / "config" / "brain.json"


def default_state_path() -> Path:
    return repo_root() / "llm" / "config" / "brain-state.json"


load_dotenv(repo_root() / ".env")


def _bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _list_env(name: str, default: list[str]) -> list[str]:
    raw = os.getenv(name)
    if raw is None:
        return list(default)
    items = [item.strip() for item in raw.split(",")]
    return [item for item in items if item] or list(default)


def _current_platform() -> str:
    return platform.system().strip().lower() or "unknown"


def _default_allowed_commands() -> list[str]:
    system = _current_platform()
    base = ["code", "firefox", "google-chrome", "chromium", "spotify"]
    if system == "darwin":
        return ["open"] + base
    if system == "windows":
        return ["cmd", "explorer", "start", "powershell", "wt", "code", "chrome", "msedge", "notepad"]
    return ["xdg-open", "gio", "nautilus", "thunar", "gnome-terminal", "konsole", "kitty", "wezterm"] + base


def _default_app_aliases() -> dict[str, list[str]]:
    system = _current_platform()
    if system == "darwin":
        return {
            "browser": ["open"],
            "terminal": ["open"],
            "files": ["open"],
            "code": ["code"],
            "music": ["spotify"],
        }
    if system == "windows":
        return {
            "browser": ["start", "chrome", "msedge"],
            "terminal": ["wt", "powershell"],
            "files": ["explorer"],
            "code": ["code"],
            "notes": ["notepad"],
        }
    return {
        "browser": ["xdg-open", "firefox", "google-chrome", "chromium"],
        "terminal": ["kitty", "wezterm", "gnome-terminal", "konsole"],
        "files": ["nautilus", "thunar", "xdg-open"],
        "code": ["code"],
        "music": ["spotify"],
    }


def _default_model_name(provider: str) -> str:
    provider = provider.strip().lower()
    if provider in {"google", "gemini"}:
        return os.getenv("GOOGLE_MODEL", "gemini-2.5-flash")
    if provider == "groq":
        return os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    if provider == "ollama":
        return os.getenv("OLLAMA_MODEL", "gemma3:4b")
    return ""


class BrainIdentityConfig(BaseModel):
    assistant_name: str = Field(default_factory=lambda: os.getenv("BRAIN_NAME", "Sunday"))
    owner_name: str = Field(default_factory=lambda: os.getenv("BRAIN_OWNER_NAME", "Chinmay"))
    mission: str = Field(
        default_factory=lambda: os.getenv(
            "BRAIN_MISSION",
            "Operate as a centralized personal AI brain that can remember, reason, and act across devices.",
        )
    )
    personality: str = Field(
        default_factory=lambda: os.getenv(
            "BRAIN_PERSONALITY",
            "Loyal, proactive, emotionally aware, direct, and action-oriented.",
        )
    )


class BrainDeploymentConfig(BaseModel):
    node_id: str = Field(default_factory=lambda: os.getenv("BRAIN_NODE_ID", platform.node() or "local-node"))
    node_role: str = Field(default_factory=lambda: os.getenv("BRAIN_NODE_ROLE", "desktop"))
    mode: str = Field(default_factory=lambda: os.getenv("BRAIN_MODE", "local"))
    host: str = Field(default_factory=lambda: os.getenv("BRAIN_HOST", "0.0.0.0"))
    port: int = Field(default_factory=lambda: int(os.getenv("BRAIN_PORT", "8000")))
    connector_secret: str = Field(default_factory=lambda: os.getenv("BRAIN_CONNECTOR_SECRET", ""))


class BrainAutonomyConfig(BaseModel):
    self_initiation_enabled: bool = Field(default_factory=lambda: _bool_env("BRAIN_SELF_INITIATION", True))
    auto_web_enabled: bool = Field(default_factory=lambda: _bool_env("BRAIN_AUTO_WEB", True))
    allow_local_actions: bool = Field(default_factory=lambda: _bool_env("BRAIN_ALLOW_LOCAL_ACTIONS", True))
    allow_shell_commands: bool = Field(default_factory=lambda: _bool_env("BRAIN_ALLOW_SHELL_COMMANDS", True))
    max_actions_per_turn: int = Field(default_factory=lambda: int(os.getenv("BRAIN_MAX_ACTIONS_PER_TURN", "3")))
    allowed_commands: list[str] = Field(default_factory=_default_allowed_commands)
    app_aliases: dict[str, list[str]] = Field(default_factory=_default_app_aliases)


class BrainAudioConfig(BaseModel):
    stt_backend: str = Field(default_factory=lambda: os.getenv("STT_BACKEND", "auto"))
    stt_model: str = Field(default_factory=lambda: os.getenv("STT_MODEL", "whisper-large-v3-turbo"))
    local_stt_model: str = Field(default_factory=lambda: os.getenv("LOCAL_STT_MODEL", "base"))
    tts_backend: str = Field(default_factory=lambda: os.getenv("TTS_BACKEND", "piper"))
    tts_command: str | None = Field(default_factory=lambda: os.getenv("TTS_COMMAND"))
    tts_model_path: str | None = Field(default_factory=lambda: os.getenv("TTS_MODEL_PATH"))
    tts_voice: str | None = Field(default_factory=lambda: os.getenv("TTS_VOICE"))
    wake_word_enabled: bool = Field(default_factory=lambda: _bool_env("WAKE_WORD_ENABLE", False))


class BrainDesktopConfig(BaseModel):
    enabled: bool = Field(default_factory=lambda: _bool_env("DESKTOP_DAEMON_ENABLE", False))
    tray_enabled: bool = Field(default_factory=lambda: _bool_env("DESKTOP_TRAY_ENABLE", True))
    mic_enabled: bool = Field(default_factory=lambda: _bool_env("DESKTOP_MIC_ENABLE", True))
    voice_reply_enabled: bool = Field(default_factory=lambda: _bool_env("DESKTOP_VOICE_REPLY", True))
    auto_register_connector: bool = Field(default_factory=lambda: _bool_env("DESKTOP_AUTO_REGISTER_CONNECTOR", True))
    always_listen: bool = Field(default_factory=lambda: _bool_env("DESKTOP_ALWAYS_LISTEN", False))
    model_role: str = Field(default_factory=lambda: os.getenv("DESKTOP_DAEMON_MODEL_ROLE", "chat"))
    connector_id: str = Field(default_factory=lambda: os.getenv("DESKTOP_CONNECTOR_ID", "desktop"))
    sample_rate: int = Field(default_factory=lambda: int(os.getenv("DESKTOP_SAMPLE_RATE", "16000")))
    frame_ms: int = Field(default_factory=lambda: int(os.getenv("DESKTOP_FRAME_MS", "30")))
    vad_mode: int = Field(default_factory=lambda: int(os.getenv("DESKTOP_VAD_MODE", "2")))
    silence_timeout_ms: int = Field(default_factory=lambda: int(os.getenv("DESKTOP_SILENCE_TIMEOUT_MS", "1200")))
    speech_start_timeout_ms: int = Field(default_factory=lambda: int(os.getenv("DESKTOP_SPEECH_START_TIMEOUT_MS", "2500")))
    max_record_seconds: float = Field(default_factory=lambda: float(os.getenv("DESKTOP_MAX_RECORD_SECONDS", "12")))
    input_device: str | None = Field(default_factory=lambda: os.getenv("DESKTOP_INPUT_DEVICE"))
    wake_word_keywords: list[str] = Field(default_factory=lambda: _list_env("WAKE_WORD_KEYWORDS", ["jarvis"]))
    wake_word_sensitivity: float = Field(default_factory=lambda: float(os.getenv("WAKE_WORD_SENSITIVITY", "0.6")))
    announce_transcripts: bool = Field(default_factory=lambda: _bool_env("DESKTOP_ANNOUNCE_TRANSCRIPTS", False))


class BrainModelRoleConfig(BaseModel):
    provider: str = "google"
    model: str = ""
    temperature: float = 0.7
    fallback_provider: str | None = None
    fallback_model: str | None = None
    multimodal: bool = False
    supports_tools: bool = True


def _default_roles() -> dict[str, BrainModelRoleConfig]:
    chat_provider = os.getenv("MODEL_PROVIDER", "google").strip().lower()
    multimodal_provider = os.getenv("MULTIMODAL_PROVIDER", chat_provider).strip().lower()
    return {
        "chat": BrainModelRoleConfig(
            provider=chat_provider,
            model=_default_model_name(chat_provider),
            temperature=0.8,
            fallback_provider="groq" if chat_provider != "groq" else "google",
        ),
        "background": BrainModelRoleConfig(
            provider="groq",
            model=_default_model_name("groq"),
            temperature=0.2,
            fallback_provider="google",
        ),
        "reasoning": BrainModelRoleConfig(
            provider=chat_provider,
            model=os.getenv("THINKING_MODEL", _default_model_name(chat_provider)),
            temperature=0.4,
            fallback_provider="groq" if chat_provider != "groq" else "google",
        ),
        "multimodal": BrainModelRoleConfig(
            provider=multimodal_provider,
            model=os.getenv("MULTIMODAL_MODEL", _default_model_name(multimodal_provider)),
            temperature=0.6,
            fallback_provider="ollama" if multimodal_provider != "ollama" else "google",
            multimodal=True,
        ),
        "local": BrainModelRoleConfig(
            provider="ollama",
            model=_default_model_name("ollama"),
            temperature=0.4,
            fallback_provider=chat_provider,
            fallback_model=_default_model_name(chat_provider),
            multimodal=True,
        ),
    }


class BrainModelsConfig(BaseModel):
    default_role: str = "chat"
    roles: dict[str, BrainModelRoleConfig] = Field(default_factory=_default_roles)


class BrainConfig(BaseModel):
    identity: BrainIdentityConfig = Field(default_factory=BrainIdentityConfig)
    deployment: BrainDeploymentConfig = Field(default_factory=BrainDeploymentConfig)
    autonomy: BrainAutonomyConfig = Field(default_factory=BrainAutonomyConfig)
    audio: BrainAudioConfig = Field(default_factory=BrainAudioConfig)
    desktop: BrainDesktopConfig = Field(default_factory=BrainDesktopConfig)
    models: BrainModelsConfig = Field(default_factory=BrainModelsConfig)
    connector_state_path: str = Field(default_factory=lambda: str(default_state_path()))
    config_path: str = Field(default_factory=lambda: str(default_config_path()))


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


@lru_cache(maxsize=4)
def load_brain_config(path: str | None = None) -> BrainConfig:
    config_path = Path(path or os.getenv("BRAIN_CONFIG_PATH") or default_config_path())
    defaults = BrainConfig()
    merged = defaults.model_dump(mode="json")

    if config_path.exists():
        try:
            loaded = json.loads(config_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                merged = _deep_merge(merged, loaded)
        except Exception:
            pass

    merged["config_path"] = str(config_path)
    return BrainConfig.model_validate(merged)


def render_brain_system_context(config: BrainConfig | None = None) -> str:
    cfg = config or load_brain_config()
    roles = ", ".join(
        f"{name}={role.provider}:{role.model}"
        for name, role in cfg.models.roles.items()
    )
    autonomy = cfg.autonomy
    identity = cfg.identity
    deployment = cfg.deployment
    return (
        f"You are {identity.assistant_name}, the centralized AI brain for {identity.owner_name}. "
        f"Mission: {identity.mission} Personality: {identity.personality} "
        f"You run on node {deployment.node_id} as a {deployment.node_role} node in {deployment.mode} mode. "
        f"Self-initiation is {'enabled' if autonomy.self_initiation_enabled else 'disabled'}. "
        f"Automatic web research is {'enabled' if autonomy.auto_web_enabled else 'disabled'}. "
        f"Local device actions are {'enabled' if autonomy.allow_local_actions else 'disabled'}. "
        f"Desktop daemon is {'enabled' if cfg.desktop.enabled else 'disabled'}. "
        f"Remember people, relationships, preferences, and open loops aggressively. "
        f"Use device tools when the user wants real actions on this machine. "
        f"Use web research tools when freshness matters. "
        f"Model roles available: {roles}."
    )
