# Sunday Brain Runtime

Sunday now has a central runtime layer designed to behave more like a persistent personal operating system than a single chat loop.

## What changed

- One shared runtime boots the graph, services, connectors, and action executor.
- Model routing is role-based, so `chat`, `background`, `reasoning`, `multimodal`, and `local` can use different providers.
- Local actions are first-class, with tools for opening apps, opening URLs, and running allowed commands.
- External services can register themselves as connectors against the same brain.
- Audio transcription is supported through Groq STT or a local Whisper CLI fallback.
- A native desktop daemon can run on your machine with wake word listening, microphone capture, tray controls, and spoken responses.

## New runtime endpoints

- `GET /brain/status`
- `GET /brain/profile`
- `GET /brain/connectors`
- `POST /brain/connectors/register`
- `POST /brain/actions/run`
- `POST /brain/transcribe`
- `POST /brain/ingest`
- `GET /brain/desktop/status`
- `POST /brain/desktop/start`
- `POST /brain/desktop/stop`
- `POST /brain/desktop/listen`

## Pi and multi-node deployment

- Run the FastAPI server on the always-on node you want to act as the central brain.
- Point Telegram, WhatsApp, your desktop helper, or Pi services at that API.
- Register each client as a connector so the brain can keep a known network of surfaces.
- Use the `local` model role with Ollama on constrained hardware like a Pi 4, and keep `background` or `chat` on remote providers when needed.
- Run `python -m llm.desktop` on your main machine when you want a local Jarvis-style companion process with microphone and wake-word support.

## Config

Use `llm/config/brain.example.json` as the template for:

- device/app aliases
- autonomy policy
- provider/model routing
- audio/STT behavior
- desktop daemon behavior
- node identity for desktop, Pi, or hosted deployment
