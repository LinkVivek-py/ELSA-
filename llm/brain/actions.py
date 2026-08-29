from __future__ import annotations

import platform
import shlex
import shutil
import subprocess
import webbrowser
from pathlib import Path

from pydantic import BaseModel, Field

from .config import BrainAutonomyConfig, load_brain_config


class DeviceActionResult(BaseModel):
    ok: bool
    action: str
    target: str
    command: list[str] = Field(default_factory=list)
    detail: str


class DeviceActionExecutor:
    def __init__(self, autonomy: BrainAutonomyConfig | None = None):
        self.autonomy = autonomy or load_brain_config().autonomy

    def list_known_apps(self) -> dict[str, list[str]]:
        return dict(self.autonomy.app_aliases)

    def open_url(self, url: str) -> DeviceActionResult:
        if not self.autonomy.allow_local_actions:
            return DeviceActionResult(ok=False, action="open_url", target=url, detail="Local actions are disabled.")
        cleaned = url.strip()
        if not cleaned:
            return DeviceActionResult(ok=False, action="open_url", target=url, detail="URL is empty.")
        if "://" not in cleaned:
            cleaned = f"https://{cleaned}"
        if webbrowser.open(cleaned, new=2):
            return DeviceActionResult(ok=True, action="open_url", target=cleaned, detail="Opened URL in browser.")
        return DeviceActionResult(ok=False, action="open_url", target=cleaned, detail="Browser open failed.")

    def open_app(self, app_name: str, arguments: str = "", background: bool = True) -> DeviceActionResult:
        if not self.autonomy.allow_local_actions:
            return DeviceActionResult(ok=False, action="open_app", target=app_name, detail="Local actions are disabled.")
        executable = self._resolve_app(app_name)
        if executable is None:
            return DeviceActionResult(
                ok=False,
                action="open_app",
                target=app_name,
                detail=f"Unknown or unavailable app alias: {app_name}",
            )
        command = [executable] + (shlex.split(arguments) if arguments else [])
        return self._spawn("open_app", app_name, command, background=background)

    def run_command(self, command: str, arguments: str = "", background: bool = True) -> DeviceActionResult:
        if not self.autonomy.allow_shell_commands:
            return DeviceActionResult(ok=False, action="run_command", target=command, detail="Shell commands are disabled.")
        command = command.strip()
        if not command:
            return DeviceActionResult(ok=False, action="run_command", target=command, detail="Command is empty.")

        if " " in command and not arguments:
            parsed = shlex.split(command)
        else:
            parsed = [command] + (shlex.split(arguments) if arguments else [])

        executable = parsed[0]
        if not self._is_allowed(executable):
            return DeviceActionResult(
                ok=False,
                action="run_command",
                target=command,
                command=parsed,
                detail=f"Command not allowed by policy: {executable}",
            )
        return self._spawn("run_command", command, parsed, background=background)

    def _resolve_app(self, app_name: str) -> str | None:
        name = app_name.strip().lower()
        if not name:
            return None

        aliases = self.autonomy.app_aliases.get(name, [])
        for candidate in aliases:
            if self._is_available(candidate):
                return candidate

        if self._is_allowed(name) and self._is_available(name):
            return name
        return None

    def _is_allowed(self, executable: str) -> bool:
        executable_name = Path(executable).name.lower()
        allowed = {item.lower() for item in self.autonomy.allowed_commands}
        alias_values = {
            Path(candidate).name.lower()
            for candidates in self.autonomy.app_aliases.values()
            for candidate in candidates
        }
        return executable_name in allowed or executable_name in alias_values

    def _is_available(self, executable: str) -> bool:
        if platform.system().lower() == "windows" and executable.lower() == "start":
            return True
        return shutil.which(executable) is not None

    def _spawn(self, action: str, target: str, command: list[str], background: bool) -> DeviceActionResult:
        try:
            if platform.system().lower() == "windows" and command[0].lower() == "start":
                subprocess.Popen(["cmd", "/c", "start", ""] + command[1:])
            elif background:
                subprocess.Popen(command)
            else:
                subprocess.run(command, check=True)
            return DeviceActionResult(ok=True, action=action, target=target, command=command, detail="Action executed.")
        except Exception as exc:
            return DeviceActionResult(
                ok=False,
                action=action,
                target=target,
                command=command,
                detail=f"Action failed: {exc}",
            )
