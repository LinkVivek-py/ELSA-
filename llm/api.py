import base64
import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import requests
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

current_dir = Path(__file__).resolve().parent
root_dir = current_dir.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from llm.brain.runtime import BrainChatInput, BrainConnectorRegistration, get_brain_runtime
from llm.logging_config import setup_logging
from integrations.telegram.send_telegram import send_message as send_telegram_api

setup_logging()
logger = logging.getLogger(__name__)
load_dotenv(root_dir / ".env")


class ChatRequest(BaseModel):
    message: str
    username: str
    thread_id: str = "default"
    system_prompt: str | None = None
    platform: str = "unknown"
    user_id: str | None = None
    model_role: str = "chat"
    connector_id: str | None = None


class ChatResponse(BaseModel):
    response: str


class ActionRequest(BaseModel):
    action: str
    target: str
    arguments: str = ""
    background: bool = True


class DesktopDaemonControlRequest(BaseModel):
    force: bool = False


class TranscriptionRequest(BaseModel):
    audio_base64: str | None = None
    file_path: str | None = None
    provider: str | None = None
    mime_type: str | None = None


class IngestMemoryRequest(BaseModel):
    content: str
    source: str = "external"
    tags: list[str] = Field(default_factory=list)
    importance: float = 0.6


class TelegramNotifyRequest(BaseModel):
    message: str
    chat_id: str | None = None


class TelegramNotifyPhotoRequest(BaseModel):
    image_base64: str
    caption: str | None = None
    chat_id: str | None = None


class TelegramWebhookRegistrationRequest(BaseModel):
    base_url: str | None = None
    drop_pending_updates: bool = False


class TelegramWebhookDeleteRequest(BaseModel):
    drop_pending_updates: bool = False


@asynccontextmanager
async def lifespan(app: FastAPI):
    runtime = get_brain_runtime(start=True)
    logger.info("Brain runtime started on node %s", runtime.config.deployment.node_id)
    yield
    runtime.stop()
    logger.info("Brain runtime stopped")


app = FastAPI(lifespan=lifespan, title="Sunday Brain API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _runtime():
    return get_brain_runtime()


@app.get("/health")
def health_check():
    status = _runtime().status_snapshot()
    status["status"] = "ok" if status.get("graph_ready") else "degraded"
    return status


@app.get("/brain/status")
def brain_status():
    return _runtime().status_snapshot()


@app.get("/brain/profile")
def brain_profile():
    runtime = _runtime()
    return {
        "assistant": runtime.config.identity.model_dump(mode="json"),
        "deployment": runtime.config.deployment.model_dump(mode="json"),
        "autonomy": runtime.config.autonomy.model_dump(mode="json"),
        "audio": runtime.config.audio.model_dump(mode="json"),
        "desktop": runtime.config.desktop.model_dump(mode="json"),
        "models": runtime.config.models.model_dump(mode="json"),
    }


@app.get("/brain/connectors")
def list_connectors():
    return {"connectors": [item.model_dump(mode="json") for item in _runtime().list_connectors()]}


@app.post("/brain/connectors/register")
def register_connector(request: BrainConnectorRegistration):
    try:
        record = _runtime().register_connector(request)
        return record.model_dump(mode="json")
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/brain/actions/run")
def run_action(request: ActionRequest):
    runtime = _runtime()
    action = request.action.strip().lower()
    if action == "open_url":
        result = runtime.action_executor.open_url(request.target)
    elif action == "open_app":
        result = runtime.action_executor.open_app(request.target, arguments=request.arguments, background=request.background)
    elif action == "run_command":
        result = runtime.action_executor.run_command(request.target, arguments=request.arguments, background=request.background)
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported action: {request.action}")
    return result.model_dump(mode="json")


@app.get("/brain/desktop/status")
def desktop_daemon_status():
    return _runtime().desktop_daemon_status()


@app.post("/brain/desktop/start")
def start_desktop_daemon(request: DesktopDaemonControlRequest | None = None):
    control = request or DesktopDaemonControlRequest()
    return _runtime().start_desktop_daemon(force=control.force)


@app.post("/brain/desktop/stop")
def stop_desktop_daemon():
    return _runtime().stop_desktop_daemon()


@app.post("/brain/desktop/listen")
def desktop_listen_now():
    return _runtime().desktop_listen_now()


@app.post("/brain/transcribe")
def transcribe_audio(request: TranscriptionRequest):
    runtime = _runtime()
    try:
        if request.file_path:
            result = runtime.audio_processor.transcribe_file(request.file_path, provider=request.provider)
        elif request.audio_base64:
            payload = request.audio_base64.strip()
            if payload.startswith("data:"):
                payload = payload.split(",", 1)[-1]
            audio_bytes = base64.b64decode(payload)
            suffix = ".wav"
            if request.mime_type:
                mime = request.mime_type.lower()
                if "mpeg" in mime or "mp3" in mime:
                    suffix = ".mp3"
                elif "ogg" in mime:
                    suffix = ".ogg"
                elif "webm" in mime:
                    suffix = ".webm"
            result = runtime.audio_processor.transcribe_bytes(audio_bytes, suffix=suffix, provider=request.provider)
        else:
            raise HTTPException(status_code=400, detail="Provide file_path or audio_base64.")
        return result.model_dump(mode="json")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/brain/ingest")
def ingest_memory(request: IngestMemoryRequest):
    try:
        return _runtime().remember(
            content=request.content,
            source=request.source,
            tags=request.tags,
            importance=request.importance,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    runtime = _runtime()
    try:
        result = runtime.chat(
            BrainChatInput(
                message=request.message,
                username=request.username,
                thread_id=request.thread_id,
                platform=request.platform,
                user_id=request.user_id,
                system_prompt=request.system_prompt,
                model_role=request.model_role,
                connector_id=request.connector_id,
            )
        )
        return ChatResponse(response=result.response)
    except Exception as exc:
        logger.error("Error processing chat: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/telegram/status")
def telegram_status():
    from integrations.telegram.run_bot import get_service_status

    return get_service_status()


@app.post("/telegram/webhook/register")
def telegram_register_webhook(request: TelegramWebhookRegistrationRequest | None = None):
    from integrations.telegram.run_bot import register_webhook

    control = request or TelegramWebhookRegistrationRequest()
    try:
        return register_webhook(
            base_url=control.base_url,
            drop_pending_updates=control.drop_pending_updates,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/telegram/webhook/delete")
def telegram_delete_webhook(request: TelegramWebhookDeleteRequest | None = None):
    from integrations.telegram.run_bot import delete_registered_webhook

    control = request or TelegramWebhookDeleteRequest()
    try:
        return delete_registered_webhook(drop_pending_updates=control.drop_pending_updates)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/telegram/webhook")
async def telegram_webhook(
    request: Request,
    x_telegram_bot_api_secret_token: str | None = Header(default=None),
):
    from integrations.telegram.run_bot import handle_webhook_update

    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid Telegram webhook payload")

    try:
        return handle_webhook_update(
            payload,
            runtime=_runtime(),
            secret_token=x_telegram_bot_api_secret_token,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except Exception as exc:
        logger.error("Telegram webhook processing error: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/telegram/notify")
def telegram_notify(request: TelegramNotifyRequest):
    token = os.getenv("TELEGRAM_API_TOKEN")
    if not token:
        raise HTTPException(status_code=500, detail="Missing TELEGRAM_API_TOKEN")
    target_chat_id = request.chat_id or os.getenv("TELEGRAM_CHAT_ID")
    if not target_chat_id:
        raise HTTPException(status_code=400, detail="Missing chat_id and TELEGRAM_CHAT_ID")
    try:
        send_telegram_api(
            token=token,
            chat_id=target_chat_id,
            message=request.message,
            parse_mode=None,
            disable_preview=True,
        )
        return {"ok": True}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/telegram/notify-photo")
def telegram_notify_photo(request: TelegramNotifyPhotoRequest):
    token = os.getenv("TELEGRAM_API_TOKEN")
    if not token:
        raise HTTPException(status_code=500, detail="Missing TELEGRAM_API_TOKEN")
    target_chat_id = request.chat_id or os.getenv("TELEGRAM_CHAT_ID")
    if not target_chat_id:
        raise HTTPException(status_code=400, detail="Missing chat_id and TELEGRAM_CHAT_ID")

    data = request.image_base64.strip()
    if data.startswith("data:"):
        data = data.split(",", 1)[-1]
    try:
        image_bytes = base64.b64decode(data)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid base64 image")

    try:
        url = f"https://api.telegram.org/bot{token}/sendPhoto"
        files = {"photo": ("qr.png", image_bytes)}
        payload = {"chat_id": target_chat_id}
        if request.caption:
            payload["caption"] = request.caption
        response = requests.post(url, data=payload, files=files, timeout=10)
        if response.status_code != 200:
            raise HTTPException(status_code=500, detail=response.text)
        return {"ok": True}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


if __name__ == "__main__":
    runtime = get_brain_runtime()
    uvicorn.run("llm.api:app", host=runtime.config.deployment.host, port=runtime.config.deployment.port, reload=True)
