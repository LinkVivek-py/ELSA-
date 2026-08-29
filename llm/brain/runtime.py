from __future__ import annotations

import json
import logging
import os
import shlex
import shutil
import subprocess
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel, Field

from .actions import DeviceActionExecutor
from .audio import AudioProcessor
from .config import BrainConfig, load_brain_config, render_brain_system_context, repo_root
from llm.graph.db import is_postgres_available

logger = logging.getLogger(__name__)
load_dotenv(repo_root() / ".env")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class BrainChatInput(BaseModel):
    message: str
    username: str
    thread_id: str = "default"
    platform: str = "unknown"
    user_id: str | None = None
    system_prompt: str | None = None
    model_role: str = "chat"
    connector_id: str | None = None


class BrainChatResult(BaseModel):
    response: str
    thread_id: str
    model_role: str


class BrainConnectorRegistration(BaseModel):
    connector_id: str
    name: str
    kind: str = "generic"
    url: str | None = None
    capabilities: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    shared_secret: str | None = None


class BrainConnectorRecord(BaseModel):
    connector_id: str
    name: str
    kind: str = "generic"
    url: str | None = None
    capabilities: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    node_id: str
    registered_at: str
    last_seen_at: str
    enabled: bool = True


@dataclass
class ServiceHandle:
    name: str
    thread: Any = None
    stop_event: Any = None
    process: subprocess.Popen | None = None
    service: Any = None

    def is_alive(self) -> bool:
        if self.service is not None and hasattr(self.service, "is_alive"):
            try:
                return bool(self.service.is_alive())
            except Exception:
                return False
        if self.thread is not None and hasattr(self.thread, "is_alive"):
            return bool(self.thread.is_alive())
        if self.process is not None:
            return self.process.poll() is None
        return False

    def stop(self) -> None:
        if self.service is not None and hasattr(self.service, "stop"):
            try:
                self.service.stop()
            except Exception:
                pass
        if self.stop_event is not None:
            try:
                self.stop_event.set()
            except Exception:
                pass
        if self.thread is not None and hasattr(self.thread, "join"):
            try:
                self.thread.join(timeout=5)
            except Exception:
                pass
        if self.process is not None and self.process.poll() is None:
            try:
                self.process.terminate()
            except Exception:
                pass


class BrainRuntime:
    def __init__(self, config: BrainConfig | None = None):
        self.config = config or load_brain_config()
        self._graph = None
        self._started = False
        self._lock = threading.RLock()
        self._services: dict[str, ServiceHandle] = {}
        self._connectors: dict[str, BrainConnectorRecord] = {}
        self._desktop_daemon = None
        self.action_executor = DeviceActionExecutor(self.config.autonomy)
        self.audio_processor = AudioProcessor(self.config.audio)
        self._load_connectors()

    def ensure_graph(self):
        if self._graph is None:
            from llm.graph.graph import create_graph

            self._graph = create_graph()
        return self._graph

    def start(self) -> None:
        with self._lock:
            if self._started:
                return

            graph = self.ensure_graph()
            postgres_available = is_postgres_available(log_errors=False)

            if postgres_available:
                try:
                    from llm.graph.memory.world_model import init_world_model
                    from llm.graph.memory.threads import init_threads
                    from llm.graph.memory.goals import init_goals

                    init_world_model()
                    init_threads()
                    init_goals()
                except Exception as exc:
                    logger.error("World model bootstrap failed: %s", exc)
            else:
                logger.warning(
                    "PostgreSQL is offline. Starting in degraded local mode with SQLite checkpoints and DB-backed memory/background services disabled."
                )

            self._start_thread_service("telegram", "integrations.telegram.run_bot", "start_service", graph=graph, runtime=self)
            self._start_thread_service(
                "location_observer",
                "llm.graph.tools.reminders.location_observer",
                "start_location_observer_scheduler",
                graph=graph,
            )
            if postgres_available:
                self._start_thread_service("reminder_scheduler", "llm.graph.tools.reminders.scheduler", "start_scheduler", graph=graph)
                self._start_thread_service("habit_scheduler", "llm.graph.habits.scheduler", "start_habit_scheduler")
                self._start_thread_service(
                    "daily_briefing",
                    "llm.graph.tools.reminders.daily_briefing",
                    "start_daily_briefing_scheduler",
                    graph=graph,
                )
                self._start_thread_service(
                    "proactive_engine",
                    "llm.graph.tools.reminders.proactive_engine",
                    "start_proactive_engine",
                    graph=graph,
                )
                self._start_thread_service("reflection_engine", "llm.graph.memory.reflection", "start_reflection_engine")
            self._start_whatsapp_bot()
            if self.config.desktop.enabled:
                self.start_desktop_daemon()

            self._started = True

    def stop(self) -> None:
        with self._lock:
            for handle in self._services.values():
                handle.stop()
            self._services.clear()
            self._started = False

    def chat(self, request: BrainChatInput) -> BrainChatResult:
        graph = self.ensure_graph()
        from llm.graph.nodes.helpers import extract_text
        from llm.services.location_service import set_current_location_user_id, reset_current_location_user_id

        user_id = request.user_id or request.thread_id
        initial_state = {
            "messages": [HumanMessage(content=request.message, name=request.username)],
            "thread_id": request.thread_id,
            "user_name": request.username,
            "user_id": user_id,
            "platform": request.platform,
            "model_role": request.model_role,
            "connector_id": request.connector_id,
        }
        extra_prompt = request.system_prompt or ""
        if extra_prompt:
            initial_state["system_prompt"] = extra_prompt

        config = {"configurable": {"thread_id": request.thread_id}}
        location_ctx = None
        try:
            location_ctx = set_current_location_user_id(str(user_id))
        except Exception:
            location_ctx = None

        try:
            result = graph.invoke(initial_state, config=config)
            last_ai = next((m for m in reversed(result.get("messages", [])) if isinstance(m, AIMessage)), None)
            response = extract_text(last_ai.content) if last_ai and hasattr(last_ai, "content") else ""
            return BrainChatResult(response=response, thread_id=request.thread_id, model_role=request.model_role)
        finally:
            if location_ctx is not None:
                try:
                    reset_current_location_user_id(location_ctx)
                except Exception:
                    pass

    def remember(self, content: str, source: str = "external", tags: list[str] | None = None, importance: float = 0.6) -> dict[str, Any]:
        from llm.graph.memory.episodic_memeory import EpisodicMemory

        memory = EpisodicMemory()
        memory.add_memory(content=content, importance=importance, role=source, tags=tags or [source])
        return {"ok": True, "content": content, "source": source, "tags": tags or [source]}

    def register_connector(self, request: BrainConnectorRegistration) -> BrainConnectorRecord:
        secret = self.config.deployment.connector_secret
        if secret and request.shared_secret != secret:
            raise PermissionError("Invalid connector secret.")

        now = _now_iso()
        existing = self._connectors.get(request.connector_id)
        registered_at = existing.registered_at if existing else now
        record = BrainConnectorRecord(
            connector_id=request.connector_id,
            name=request.name,
            kind=request.kind,
            url=request.url,
            capabilities=request.capabilities,
            metadata=request.metadata,
            node_id=self.config.deployment.node_id,
            registered_at=registered_at,
            last_seen_at=now,
            enabled=True,
        )
        self._connectors[request.connector_id] = record
        self._save_connectors()
        return record

    def list_connectors(self) -> list[BrainConnectorRecord]:
        return sorted(self._connectors.values(), key=lambda item: item.name.lower())

    def render_runtime_context(self, connector_id: str | None = None) -> str:
        connectors = self.list_connectors()
        connector_summary = "No external connectors registered."
        if connectors:
            preview = ", ".join(f"{item.name}({item.kind})" for item in connectors[:5])
            connector_summary = f"Known connectors: {preview}."
        source = f"Current connector: {connector_id}. " if connector_id else ""
        return f"{render_brain_system_context(self.config)} {source}{connector_summary}"

    def status_snapshot(self) -> dict[str, Any]:
        return {
            "assistant": self.config.identity.assistant_name,
            "owner": self.config.identity.owner_name,
            "node_id": self.config.deployment.node_id,
            "node_role": self.config.deployment.node_role,
            "mode": self.config.deployment.mode,
            "graph_ready": self._graph is not None,
            "postgres_available": is_postgres_available(log_errors=False),
            "services": {name: handle.is_alive() for name, handle in self._services.items()},
            "connectors": [item.model_dump(mode="json") for item in self.list_connectors()],
            "desktop": self.desktop_daemon_status(),
            "autonomy": {
                "self_initiation_enabled": self.config.autonomy.self_initiation_enabled,
                "auto_web_enabled": self.config.autonomy.auto_web_enabled,
                "allow_local_actions": self.config.autonomy.allow_local_actions,
                "allow_shell_commands": self.config.autonomy.allow_shell_commands,
            },
            "models": {
                name: role.model_dump(mode="json")
                for name, role in self.config.models.roles.items()
            },
        }

    def start_desktop_daemon(self, force: bool = False) -> dict[str, Any]:
        if not force and not self.config.desktop.enabled:
            return {"enabled": False, "started": False, "reason": "Desktop daemon is disabled in config."}
        if self._desktop_daemon is None:
            from llm.desktop.daemon import DesktopDaemon

            self._desktop_daemon = DesktopDaemon(self)
            self._services["desktop_daemon"] = ServiceHandle(name="desktop_daemon", service=self._desktop_daemon)
        self._desktop_daemon.start()
        return self.desktop_daemon_status()

    def stop_desktop_daemon(self) -> dict[str, Any]:
        if self._desktop_daemon is None:
            return {"enabled": self.config.desktop.enabled, "started": False, "alive": False}
        self._desktop_daemon.stop()
        return self.desktop_daemon_status()

    def desktop_daemon_status(self) -> dict[str, Any]:
        if self._desktop_daemon is None:
            return {
                "enabled": self.config.desktop.enabled,
                "started": False,
                "alive": False,
                "mic_enabled": self.config.desktop.mic_enabled,
                "tray_enabled": self.config.desktop.tray_enabled,
                "voice_reply_enabled": self.config.desktop.voice_reply_enabled,
                "wake_word_enabled": self.config.audio.wake_word_enabled,
            }
        return self._desktop_daemon.status_snapshot()

    def desktop_listen_now(self) -> dict[str, Any]:
        if self._desktop_daemon is None:
            self.start_desktop_daemon(force=True)
        return self._desktop_daemon.trigger_listen()

    def _start_thread_service(self, service_name: str, module_name: str, function_name: str, **kwargs) -> None:
        try:
            module = __import__(module_name, fromlist=[function_name])
            starter = getattr(module, function_name)
            started = starter(**kwargs)
            if isinstance(started, ServiceHandle):
                self._services[service_name] = started
                return
            if isinstance(started, tuple):
                thread = started[0] if len(started) > 0 else None
                stop_event = started[1] if len(started) > 1 else None
                service = started[2] if len(started) > 2 else None
                self._services[service_name] = ServiceHandle(
                    name=service_name,
                    thread=thread,
                    stop_event=stop_event,
                    service=service,
                )
                return
            if started is not None:
                self._services[service_name] = ServiceHandle(name=service_name, service=started)
                return
            self._services[service_name] = ServiceHandle(name=service_name)
        except Exception as exc:
            logger.error("%s not started: %s", service_name, exc)

    def _whatsapp_status(self):
        status_url = os.getenv("WHATSAPP_STATUS_URL", "http://localhost:3000/status")
        try:
            response = requests.get(status_url, timeout=2)
            if response.status_code != 200:
                return None
            return response.json()
        except Exception:
            return None

    def _start_whatsapp_bot(self) -> None:
        autostart = os.getenv("WHATSAPP_BOT_AUTOSTART", "true").strip().lower() not in {"0", "false", "no", "off"}
        if not autostart:
            return
        if self._whatsapp_status() is not None:
            return
        bot_dir = repo_root() / "integrations" / "whatsapp"
        cmd = shlex.split(os.getenv("WHATSAPP_BOT_CMD", "node index.js"))
        if not cmd:
            return
        if shutil.which(cmd[0]) is None:
            logger.info("Skipping WhatsApp bot autostart because '%s' is not installed.", cmd[0])
            return
        try:
            process = subprocess.Popen(cmd, cwd=str(bot_dir), env=os.environ.copy())
            self._services["whatsapp"] = ServiceHandle(name="whatsapp", process=process)
        except Exception as exc:
            logger.error("WhatsApp bot autostart failed: %s", exc)

    def _load_connectors(self) -> None:
        path = Path(self.config.connector_state_path)
        if not path.exists():
            self._connectors = {}
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            entries = payload.get("connectors", []) if isinstance(payload, dict) else []
            self._connectors = {
                entry["connector_id"]: BrainConnectorRecord.model_validate(entry)
                for entry in entries
                if isinstance(entry, dict) and entry.get("connector_id")
            }
        except Exception:
            self._connectors = {}

    def _save_connectors(self) -> None:
        path = Path(self.config.connector_state_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "updated_at": _now_iso(),
            "node_id": self.config.deployment.node_id,
            "connectors": [item.model_dump(mode="json") for item in self.list_connectors()],
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


_runtime: BrainRuntime | None = None


def get_brain_runtime(start: bool = False) -> BrainRuntime:
    global _runtime
    if _runtime is None:
        _runtime = BrainRuntime(load_brain_config())
    if start:
        _runtime.start()
    return _runtime
