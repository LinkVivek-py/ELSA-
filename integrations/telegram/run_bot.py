#!/usr/bin/env python3
from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Tuple

import requests

# Add repo root to path BEFORE internal imports
current_dir = Path(__file__).resolve().parent
repo_root = current_dir.parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

logger = logging.getLogger(__name__)

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from llm.graph.nodes.helpers import extract_text
from llm.graph.nodes.map_user import map_user
from llm.graph.tools.reminders.weakup_tools import set_current_chat_id, reset_current_chat_id
from llm.services.location_service import (
    LocationService,
    reset_current_location_user_id,
    set_current_location_user_id,
)

try:
    from llm.graph.graph import create_graph
    from integrations.telegram.send_telegram import (
        delete_webhook,
        get_me,
        get_webhook_info,
        send_chat_action,
        send_message,
        set_my_commands,
        set_webhook,
    )
except ImportError as e:
    print(f"Import Error: {e}")
    sys.exit(1)

location_service = LocationService()

TELEGRAM_MAX_MESSAGE_LENGTH = 4096
DEFAULT_ALLOWED_UPDATES = ["message", "edited_message"]
BOT_COMMANDS = [
    {"command": "help", "description": "Show quick commands"},
    {"command": "status", "description": "Brain and Telegram status"},
    {"command": "desktop", "description": "Desktop daemon controls"},
    {"command": "listen", "description": "Trigger desktop microphone"},
    {"command": "open", "description": "Open app or URL on this machine"},
    {"command": "local", "description": "Chat with the local model role"},
    {"command": "reason", "description": "Chat with the reasoning role"},
    {"command": "model", "description": "Use a specific model role"},
]
TELEGRAM_UNKNOWN_USER_LABELS = {"Unknown", "User Not in List Ask for Further Information"}


@dataclass
class TelegramService:
    mode: str
    ready: bool = False
    thread: threading.Thread | None = None
    stop_event: threading.Event | None = None
    webhook_url: str | None = None
    commands_synced: bool = False
    last_error: str | None = None

    def is_alive(self) -> bool:
        if self.mode == "polling":
            return bool(self.thread and self.thread.is_alive())
        return self.ready

    def stop(self) -> None:
        if self.stop_event is not None:
            self.stop_event.set()
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=5)


def load_env():
    load_dotenv(repo_root / ".env")


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _env_list(name: str, default: list[str] | None = None) -> list[str]:
    raw = os.getenv(name)
    if raw is None:
        return list(default or [])
    values = [item.strip() for item in raw.split(",")]
    return [item for item in values if item]


def _should_enable_bot() -> bool:
    return _env_bool("TELEGRAM_BOT_ENABLE", True)


def _telegram_token(token: str | None = None) -> str | None:
    return token or os.getenv("TELEGRAM_API_TOKEN")


def _telegram_transport() -> str:
    raw = os.getenv("TELEGRAM_TRANSPORT", "auto").strip().lower()
    if raw in {"polling", "webhook"}:
        return raw
    return "webhook" if _webhook_base_url() else "polling"


def _webhook_base_url() -> str:
    return (
        os.getenv("TELEGRAM_WEBHOOK_BASE_URL")
        or os.getenv("PUBLIC_BASE_URL")
        or os.getenv("APP_PUBLIC_URL")
        or ""
    ).strip()


def _webhook_path() -> str:
    raw = os.getenv("TELEGRAM_WEBHOOK_PATH", "/telegram/webhook").strip() or "/telegram/webhook"
    return raw if raw.startswith("/") else f"/{raw}"


def _webhook_secret() -> str | None:
    secret = os.getenv("TELEGRAM_WEBHOOK_SECRET", "").strip()
    return secret or None


def _allowed_updates() -> list[str]:
    return _env_list("TELEGRAM_ALLOWED_UPDATES", DEFAULT_ALLOWED_UPDATES) or list(DEFAULT_ALLOWED_UPDATES)


def _poll_timeout() -> int:
    try:
        return max(2, int(os.getenv("TELEGRAM_POLL_TIMEOUT", "25")))
    except Exception:
        return 25


def _webhook_url(base_url: str | None = None) -> str | None:
    root = (base_url or _webhook_base_url()).strip().rstrip("/")
    if not root:
        return None
    return f"{root}{_webhook_path()}"


def _trusted_chat_ids() -> set[str]:
    trusted = set(_env_list("TELEGRAM_ADMIN_CHAT_IDS"))
    default_chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if default_chat_id:
        trusted.add(default_chat_id)
    return trusted


def _trusted_user_ids() -> set[str]:
    return set(_env_list("TELEGRAM_ADMIN_USER_IDS"))


def _is_trusted_operator(chat_id: str, user_id: str) -> bool:
    trusted_chats = _trusted_chat_ids()
    trusted_users = _trusted_user_ids()
    if user_id in trusted_users:
        return True
    if chat_id in trusted_chats:
        return True
    if not trusted_chats and not trusted_users:
        default_chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
        return bool(default_chat_id and chat_id == default_chat_id)
    return False


def _send_typing(token: str, chat_id: str) -> None:
    try:
        send_chat_action(token, chat_id, "typing")
    except Exception:
        pass


def _split_message(text: str, limit: int = TELEGRAM_MAX_MESSAGE_LENGTH) -> list[str]:
    if len(text) <= limit:
        return [text]
    chunks = []
    while text:
        if len(text) <= limit:
            chunks.append(text)
            break
        split_at = text.rfind("\n", 0, limit)
        if split_at < limit // 2:
            split_at = text.rfind(" ", 0, limit)
        if split_at < limit // 4:
            split_at = limit
        chunks.append(text[:split_at])
        text = text[split_at:].lstrip("\n")
    return chunks


def _command_keyboard() -> dict[str, Any]:
    return {
        "keyboard": [
            [{"text": "/status"}, {"text": "/desktop"}],
            [{"text": "/listen"}, {"text": "/help"}],
        ],
        "resize_keyboard": True,
        "is_persistent": True,
    }


def _send_response(
    token: str,
    chat_id: str,
    text: str,
    *,
    reply_markup: dict[str, Any] | None = None,
    disable_preview: bool = True,
) -> None:
    chunks = _split_message(text)
    for index, chunk in enumerate(chunks):
        send_message(
            token=token,
            chat_id=chat_id,
            message=chunk,
            parse_mode=None,
            disable_preview=disable_preview,
            reply_markup=reply_markup if index == 0 else None,
        )


def _display_name(username: str, mapped_user_name: str) -> str:
    return mapped_user_name if mapped_user_name not in TELEGRAM_UNKNOWN_USER_LABELS else username


def _parse_command(text: str) -> tuple[str, str]:
    first_line = text.strip().splitlines()[0]
    parts = first_line.split(maxsplit=1)
    command = parts[0][1:].split("@", 1)[0].strip().lower()
    arguments = parts[1].strip() if len(parts) > 1 else ""
    return command, arguments


def _chat_with_brain(
    *,
    text: str,
    runtime=None,
    graph=None,
    chat_id: str,
    user_id: str,
    username: str,
    model_role: str = "chat",
    system_prompt: str | None = None,
) -> str:
    if runtime is not None:
        from llm.brain.runtime import BrainChatInput

        result = runtime.chat(
            BrainChatInput(
                message=text,
                username=username,
                thread_id=chat_id,
                user_id=user_id,
                platform="telegram",
                model_role=model_role,
                connector_id=f"telegram:{chat_id}",
                system_prompt=system_prompt,
            )
        )
        return result.response or ""

    if graph is None:
        graph = create_graph()

    inputs = {
        "messages": [HumanMessage(content=text)],
        "platform": "telegram",
        "thread_id": chat_id,
        "user_name": username,
        "user_id": user_id,
        "model_role": model_role,
    }
    if system_prompt:
        inputs["system_prompt"] = system_prompt

    result = graph.invoke(inputs, config={"configurable": {"thread_id": chat_id}})
    messages = result.get("messages", [])
    last_ai = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
    return extract_text(last_ai.content) if last_ai and last_ai.content else ""


def _format_status_text(runtime=None) -> str:
    if runtime is None:
        return "Runtime-backed status is unavailable in standalone graph mode."

    status = runtime.status_snapshot()
    services = ", ".join(
        f"{name}={'on' if alive else 'off'}" for name, alive in status.get("services", {}).items()
    ) or "none"
    chat_model = status.get("models", {}).get("chat", {})
    transport = _telegram_transport()
    lines = [
        "Sunday status",
        f"node: {status.get('node_id')}",
        f"mode: {status.get('mode')}",
        f"graph: {'ready' if status.get('graph_ready') else 'down'}",
        f"postgres: {'online' if status.get('postgres_available') else 'offline'}",
        f"telegram: {transport}",
        f"services: {services}",
        f"chat model: {chat_model.get('provider')}:{chat_model.get('model')}",
    ]
    return "\n".join(lines)


def _format_desktop_status(runtime=None) -> str:
    if runtime is None:
        return "Desktop controls require the main runtime, not standalone graph mode."
    status = runtime.desktop_daemon_status()
    return "\n".join(
        [
            "Desktop status",
            f"enabled: {status.get('enabled')}",
            f"started: {status.get('started')}",
            f"alive: {status.get('alive')}",
            f"mic: {status.get('mic_enabled')}",
            f"tray: {status.get('tray_enabled')}",
            f"voice_reply: {status.get('voice_reply_enabled')}",
            f"wake_word: {status.get('wake_word_enabled')}",
            f"wake_ready: {status.get('wake_word_ready')}",
            f"last_error: {status.get('last_error') or 'none'}",
        ]
    )


def _format_help_text() -> str:
    commands = [
        "/status - brain, services, and chat model",
        "/desktop - desktop daemon status",
        "/desktop start|stop|listen - control desktop daemon",
        "/listen - alias for /desktop listen",
        "/open <app|url> - open something on this machine",
        "/local <message> - ask the local model role",
        "/reason <message> - ask the reasoning role",
        "/model <role> <message> - choose a specific model role",
        "/help - show this help",
    ]
    return "Sunday Telegram control panel\n" + "\n".join(commands)


def _format_model_roles(runtime=None) -> str:
    if runtime is None:
        roles = ["chat", "reasoning", "local", "multimodal", "background"]
        return "Available model roles: " + ", ".join(roles)
    roles = runtime.config.models.roles
    details = [f"{name}={role.provider}:{role.model}" for name, role in roles.items()]
    return "Available model roles\n" + "\n".join(details)


def _handle_model_prompt(
    token: str,
    chat_id: str,
    user_id: str,
    username: str,
    *,
    role: str,
    prompt: str,
    runtime=None,
    graph=None,
) -> bool:
    if not prompt:
        _send_response(token, chat_id, f"Usage: /model {role or '<role>'} <message>")
        return True
    response = _chat_with_brain(
        text=prompt,
        runtime=runtime,
        graph=graph,
        chat_id=chat_id,
        user_id=user_id,
        username=username,
        model_role=role,
    )
    _send_response(token, chat_id, response or "No response.")
    return True


def _handle_command(
    token: str,
    chat_id: str,
    user_id: str,
    username: str,
    text: str,
    *,
    runtime=None,
    graph=None,
) -> bool:
    command, arguments = _parse_command(text)
    trusted = _is_trusted_operator(chat_id, user_id)

    if command in {"start", "help"}:
        _send_response(token, chat_id, _format_help_text(), reply_markup=_command_keyboard())
        return True

    if command == "status":
        _send_response(token, chat_id, _format_status_text(runtime=runtime))
        return True

    if command in {"desktop", "listen"}:
        if runtime is None:
            _send_response(token, chat_id, "Desktop controls need the main runtime.")
            return True
        if command == "listen":
            arguments = "listen"
        action = (arguments or "status").strip().lower()
        if action == "status":
            _send_response(token, chat_id, _format_desktop_status(runtime=runtime))
            return True
        if not trusted:
            _send_response(token, chat_id, "Desktop control is allowed only from a trusted Telegram chat.")
            return True
        if action == "start":
            result = runtime.start_desktop_daemon(force=True)
            _send_response(token, chat_id, "Desktop daemon start requested.\n" + _format_desktop_status(runtime=runtime))
            return True
        if action == "stop":
            runtime.stop_desktop_daemon()
            _send_response(token, chat_id, "Desktop daemon stop requested.")
            return True
        if action == "listen":
            runtime.desktop_listen_now()
            _send_response(token, chat_id, "Desktop microphone trigger sent.")
            return True
        _send_response(token, chat_id, "Use /desktop, /desktop start, /desktop stop, or /desktop listen.")
        return True

    if command == "open":
        if runtime is None:
            _send_response(token, chat_id, "Open actions need the main runtime.")
            return True
        if not trusted:
            _send_response(token, chat_id, "Local actions are allowed only from a trusted Telegram chat.")
            return True
        if not arguments:
            _send_response(token, chat_id, "Usage: /open <app|url>")
            return True
        if arguments.startswith(("http://", "https://")) or "." in arguments.split()[0]:
            result = runtime.action_executor.open_url(arguments)
        else:
            app_parts = arguments.split(maxsplit=1)
            app_name = app_parts[0]
            app_args = app_parts[1] if len(app_parts) > 1 else ""
            result = runtime.action_executor.open_app(app_name, arguments=app_args)
        _send_response(token, chat_id, f"{result.action}: {'ok' if result.ok else 'failed'}\n{result.detail}")
        return True

    if command == "local":
        return _handle_model_prompt(
            token,
            chat_id,
            user_id,
            username,
            role="local",
            prompt=arguments,
            runtime=runtime,
            graph=graph,
        )

    if command in {"reason", "reasoning"}:
        return _handle_model_prompt(
            token,
            chat_id,
            user_id,
            username,
            role="reasoning",
            prompt=arguments,
            runtime=runtime,
            graph=graph,
        )

    if command == "model":
        if not arguments:
            _send_response(token, chat_id, _format_model_roles(runtime=runtime))
            return True
        parts = arguments.split(maxsplit=1)
        role = parts[0].strip().lower()
        prompt = parts[1] if len(parts) > 1 else ""
        if runtime is not None and role not in runtime.config.models.roles:
            _send_response(token, chat_id, f"Unknown model role: {role}\n\n{_format_model_roles(runtime=runtime)}")
            return True
        return _handle_model_prompt(
            token,
            chat_id,
            user_id,
            username,
            role=role,
            prompt=prompt,
            runtime=runtime,
            graph=graph,
        )

    _send_response(token, chat_id, f"Unknown command: /{command}\n\n{_format_help_text()}")
    return True


def _extract_message_fields(message_data: dict[str, Any]) -> tuple[str, str, str, str]:
    chat_id = str(message_data["chat"]["id"])
    user_id = str(message_data["from"]["id"])
    username = message_data["from"].get("username", "Unknown")
    mapped_user_name = str(map_user(user_id))
    return chat_id, user_id, username, _display_name(username, mapped_user_name)


def process_message(token: str, message_data: dict[str, Any], *, graph=None, runtime=None) -> bool:
    chat_id, user_id, username, display_name = _extract_message_fields(message_data)
    text = message_data.get("text", "") or message_data.get("caption", "")

    if "location" in message_data:
        loc = message_data.get("location", {})
        lat = loc.get("latitude")
        lng = loc.get("longitude")
        if lat is not None and lng is not None:
            logger.info("📍 [Telegram] Location from %s: %s, %s", display_name, lat, lng)
            location_service.update_location(
                user_id=user_id,
                latitude=lat,
                longitude=lng,
                chat_id=chat_id,
            )
            if "edit_date" in message_data and not text:
                return True
            if not text:
                return True

    if not text:
        return False

    token_ctx = None
    location_user_ctx = None

    logger.info("📩 [Telegram] From %s (%s): %s", display_name, chat_id, text[:120])
    _send_typing(token, chat_id)

    try:
        token_ctx = set_current_chat_id(chat_id)
        location_user_ctx = set_current_location_user_id(user_id)

        if text.lstrip().startswith("/"):
            return _handle_command(
                token,
                chat_id,
                user_id,
                display_name,
                text,
                runtime=runtime,
                graph=graph,
            )

        text_out = _chat_with_brain(
            text=text,
            runtime=runtime,
            graph=graph,
            chat_id=chat_id,
            user_id=user_id,
            username=display_name,
            model_role="chat",
        )
        if text_out:
            _send_response(token, chat_id, text_out)
            logger.info("📤 [Telegram] To %s: %s", display_name, text_out[:120])
        return True
    except Exception as e:
        logger.error("Error processing message from %s: %s", display_name, e, exc_info=True)
        try:
            _send_response(token, chat_id, "Something broke on my end. Give me a sec and try again.")
        except Exception:
            pass
        return False
    finally:
        if token_ctx is not None:
            try:
                reset_current_chat_id(token_ctx)
            except Exception:
                pass
        if location_user_ctx is not None:
            try:
                reset_current_location_user_id(location_user_ctx)
            except Exception:
                pass


def handle_update(update_data: dict[str, Any], *, token: str | None = None, graph=None, runtime=None) -> dict[str, Any]:
    load_env()
    resolved_token = _telegram_token(token)
    if not resolved_token:
        raise RuntimeError("TELEGRAM_API_TOKEN not found.")

    handled = False
    if "message" in update_data:
        handled = process_message(resolved_token, update_data["message"], graph=graph, runtime=runtime)
    elif "edited_message" in update_data:
        handled = process_message(resolved_token, update_data["edited_message"], graph=graph, runtime=runtime)
    return {"ok": True, "handled": handled}


def handle_webhook_update(
    update_data: dict[str, Any],
    *,
    token: str | None = None,
    graph=None,
    runtime=None,
    secret_token: str | None = None,
) -> dict[str, Any]:
    expected_secret = _webhook_secret()
    if expected_secret and secret_token != expected_secret:
        raise PermissionError("Invalid Telegram webhook secret.")
    return handle_update(update_data, token=token, graph=graph, runtime=runtime)


def get_updates(token: str, offset: int | None = None, timeout: int | None = None):
    wait_seconds = timeout or _poll_timeout()
    url = f"https://api.telegram.org/bot{token}/getUpdates"
    params: dict[str, Any] = {
        "timeout": wait_seconds,
        "allowed_updates": json.dumps(_allowed_updates()),
    }
    if offset is not None:
        params["offset"] = offset

    try:
        response = requests.get(url, params=params, timeout=wait_seconds + 10)
        return response.json()
    except Exception as e:
        return {"_error": True, "_exception": e}


def run_polling(graph=None, runtime=None, token: Optional[str] = None, stop_event: Optional[threading.Event] = None):
    load_env()
    if not _should_enable_bot():
        logger.info("Telegram bot disabled via TELEGRAM_BOT_ENABLE.")
        return

    resolved_token = _telegram_token(token)
    if not resolved_token:
        logger.error("TELEGRAM_API_TOKEN not found.")
        return

    if runtime is None and graph is None:
        logger.info("Initializing Graph for Telegram polling...")
        graph = create_graph()

    logger.info("Telegram Bot Started. Long-polling for updates...")

    offset = None
    consecutive_errors = 0
    max_backoff = 120

    while True:
        if stop_event and stop_event.is_set():
            logger.info("Telegram bot stopping...")
            break

        updates = get_updates(resolved_token, offset, timeout=_poll_timeout())

        if updates is None or (isinstance(updates, dict) and updates.get("_error")):
            consecutive_errors += 1
            backoff = min(2 ** consecutive_errors, max_backoff)
            exc = updates.get("_exception", "unknown") if isinstance(updates, dict) else "null response"
            if consecutive_errors <= 1 or consecutive_errors == 5 or consecutive_errors % 10 == 0:
                logger.error(
                    "Error fetching Telegram updates (x%d, backoff %ds): %s",
                    consecutive_errors,
                    backoff,
                    str(exc)[:150],
                )
            time.sleep(backoff)
            continue

        if updates and updates.get("ok"):
            consecutive_errors = 0
            for update in updates["result"]:
                update_id = update["update_id"]
                offset = update_id + 1
                handle_update(update, token=resolved_token, graph=graph, runtime=runtime)


def start_polling(graph=None, runtime=None, token: Optional[str] = None) -> Tuple[Optional[threading.Thread], Optional[threading.Event]]:
    stop_event = threading.Event()
    thread = threading.Thread(
        target=run_polling,
        kwargs={"graph": graph, "runtime": runtime, "token": token, "stop_event": stop_event},
        daemon=True,
        name="telegram-polling",
    )
    thread.start()
    return thread, stop_event


def sync_bot_commands(token: str | None = None) -> bool:
    load_env()
    resolved_token = _telegram_token(token)
    if not resolved_token:
        return False
    try:
        set_my_commands(resolved_token, BOT_COMMANDS)
        return True
    except Exception as exc:
        logger.error("Telegram command sync failed: %s", exc)
        return False


def register_webhook(
    *,
    token: str | None = None,
    base_url: str | None = None,
    drop_pending_updates: bool = False,
) -> dict[str, Any]:
    load_env()
    resolved_token = _telegram_token(token)
    if not resolved_token:
        raise RuntimeError("TELEGRAM_API_TOKEN not found.")

    webhook_url = _webhook_url(base_url)
    if not webhook_url:
        raise RuntimeError("Missing TELEGRAM_WEBHOOK_BASE_URL (or base_url argument).")

    sync_bot_commands(resolved_token)
    set_webhook(
        resolved_token,
        webhook_url,
        secret_token=_webhook_secret(),
        allowed_updates=_allowed_updates(),
        drop_pending_updates=drop_pending_updates,
    )
    info = get_webhook_info(resolved_token).get("result", {})
    return {
        "ok": True,
        "transport": "webhook",
        "webhook_url": webhook_url,
        "webhook_info": info,
    }


def delete_registered_webhook(*, token: str | None = None, drop_pending_updates: bool = False) -> dict[str, Any]:
    load_env()
    resolved_token = _telegram_token(token)
    if not resolved_token:
        raise RuntimeError("TELEGRAM_API_TOKEN not found.")
    delete_webhook(resolved_token, drop_pending_updates=drop_pending_updates)
    info = get_webhook_info(resolved_token).get("result", {})
    return {"ok": True, "transport": "polling", "webhook_info": info}


def get_service_status(token: str | None = None) -> dict[str, Any]:
    load_env()
    resolved_token = _telegram_token(token)
    transport = _telegram_transport()
    status: dict[str, Any] = {
        "enabled": _should_enable_bot(),
        "transport": transport,
        "webhook_url": _webhook_url(),
        "webhook_path": _webhook_path(),
        "trusted_chat_ids": sorted(_trusted_chat_ids()),
        "trusted_user_ids": sorted(_trusted_user_ids()),
        "allowed_updates": _allowed_updates(),
        "commands": BOT_COMMANDS,
    }
    if not resolved_token:
        return status

    try:
        status["bot"] = get_me(resolved_token).get("result", {})
    except Exception as exc:
        status["bot_error"] = str(exc)
    try:
        status["webhook_info"] = get_webhook_info(resolved_token).get("result", {})
    except Exception as exc:
        status["webhook_error"] = str(exc)
    return status


def start_service(graph=None, runtime=None, token: Optional[str] = None) -> TelegramService:
    load_env()
    service = TelegramService(mode="disabled", ready=False)

    if not _should_enable_bot():
        logger.info("Telegram bot disabled via TELEGRAM_BOT_ENABLE.")
        return service

    resolved_token = _telegram_token(token)
    if not resolved_token:
        service.last_error = "Missing TELEGRAM_API_TOKEN"
        logger.error(service.last_error)
        return service

    service.commands_synced = sync_bot_commands(resolved_token)
    transport = _telegram_transport()

    if transport == "webhook":
        webhook_url = _webhook_url()
        if webhook_url:
            try:
                register_webhook(token=resolved_token, drop_pending_updates=False)
                logger.info("Telegram webhook configured: %s", webhook_url)
                service.mode = "webhook"
                service.webhook_url = webhook_url
                service.ready = True
                return service
            except Exception as exc:
                logger.error("Telegram webhook setup failed, falling back to polling: %s", exc)
                service.last_error = str(exc)
        else:
            logger.warning("Telegram webhook mode requested but TELEGRAM_WEBHOOK_BASE_URL is missing. Falling back to polling.")

    if _env_bool("TELEGRAM_CLEAR_WEBHOOK_ON_POLLING", True):
        try:
            delete_webhook(resolved_token, drop_pending_updates=False)
        except Exception as exc:
            logger.warning("Telegram webhook cleanup before polling failed: %s", exc)

    thread, stop_event = start_polling(graph=graph, runtime=runtime, token=resolved_token)
    service.mode = "polling"
    service.thread = thread
    service.stop_event = stop_event
    service.ready = True
    return service


def main():
    service = start_service()
    if service.mode == "polling":
        while service.is_alive():
            time.sleep(1)
    elif service.mode == "webhook":
        logger.info("Telegram webhook mode is active. Updates will arrive through the API endpoint.")


if __name__ == "__main__":
    main()
