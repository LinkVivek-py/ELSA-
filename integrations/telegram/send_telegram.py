#!/usr/bin/env python3
import argparse
import os
import sys
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv


def load_env():
    repo_root = Path(__file__).resolve().parents[2]
    load_dotenv(repo_root / ".env")


def telegram_api_request(
    token: str,
    method: str,
    *,
    payload: dict[str, Any] | None = None,
    files: dict[str, Any] | None = None,
    timeout: int = 10,
) -> dict[str, Any]:
    url = f"https://api.telegram.org/bot{token}/{method}"
    if files:
        response = requests.post(url, data=payload or {}, files=files, timeout=timeout)
    else:
        response = requests.post(url, json=payload or {}, timeout=timeout)

    if response.status_code != 200:
        raise RuntimeError(f"Telegram API error {response.status_code}: {response.text}")

    data = response.json()
    if not data.get("ok"):
        raise RuntimeError(f"Telegram API returned ok=false: {data}")
    return data


def get_me(token: str) -> dict[str, Any]:
    return telegram_api_request(token, "getMe")


def get_webhook_info(token: str) -> dict[str, Any]:
    return telegram_api_request(token, "getWebhookInfo")


def delete_webhook(token: str, drop_pending_updates: bool = False) -> dict[str, Any]:
    return telegram_api_request(
        token,
        "deleteWebhook",
        payload={"drop_pending_updates": drop_pending_updates},
    )


def set_webhook(
    token: str,
    webhook_url: str,
    *,
    secret_token: str | None = None,
    allowed_updates: list[str] | None = None,
    drop_pending_updates: bool = False,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "url": webhook_url,
        "drop_pending_updates": drop_pending_updates,
    }
    if secret_token:
        payload["secret_token"] = secret_token
    if allowed_updates:
        payload["allowed_updates"] = allowed_updates
    return telegram_api_request(token, "setWebhook", payload=payload)


def set_my_commands(
    token: str,
    commands: list[dict[str, str]],
    *,
    scope: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"commands": commands}
    if scope:
        payload["scope"] = scope
    return telegram_api_request(token, "setMyCommands", payload=payload)


def send_chat_action(token: str, chat_id: str | int, action: str = "typing") -> dict[str, Any]:
    return telegram_api_request(
        token,
        "sendChatAction",
        payload={"chat_id": str(chat_id), "action": action},
    )


def send_message(
    token: str,
    chat_id: str | int,
    message: str,
    parse_mode: str | None,
    disable_preview: bool,
    reply_markup: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "chat_id": str(chat_id),
        "text": message,
        "disable_web_page_preview": disable_preview,
    }
    if parse_mode:
        payload["parse_mode"] = parse_mode
    if reply_markup:
        payload["reply_markup"] = reply_markup
    return telegram_api_request(token, "sendMessage", payload=payload)


def main():
    parser = argparse.ArgumentParser(description="Send a Telegram message using TELEGRAM_API_TOKEN.")
    parser.add_argument("chat_id", help="Target chat ID (user, group, or channel ID).")
    parser.add_argument("message", help="Message text to send.")
    parser.add_argument(
        "--parse-mode",
        choices=["Markdown", "MarkdownV2", "HTML"],
        default=None,
        help="Optional parse mode for the message.",
    )
    parser.add_argument(
        "--disable-preview",
        action="store_true",
        help="Disable link previews in the message.",
    )
    args = parser.parse_args()

    load_env()
    token = os.getenv("TELEGRAM_API_TOKEN")
    if not token:
        print("Missing TELEGRAM_API_TOKEN in .env or environment.", file=sys.stderr)
        sys.exit(1)

    try:
        result = send_message(
            token=token,
            chat_id=args.chat_id,
            message=args.message,
            parse_mode=args.parse_mode,
            disable_preview=args.disable_preview,
        )
    except Exception as exc:
        print(f"Failed to send message: {exc}", file=sys.stderr)
        sys.exit(1)

    message_id = result.get("result", {}).get("message_id")
    print(f"Message sent successfully. message_id={message_id}")


if __name__ == "__main__":
    main()
