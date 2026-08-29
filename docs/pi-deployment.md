# Sunday on Raspberry Pi

## What this setup does

- runs the Sunday FastAPI brain on the Pi
- uses SQLite checkpoints by default
- keeps Telegram enabled
- keeps WhatsApp off by default
- keeps wake word and tray off by default

## Files added for Pi deploy

- `.env.pi.example`
- `scripts/install_pi.sh`
- `deploy/systemd/sunday-api.service`

## Recommended flow on the Pi

```bash
git clone https://github.com/chinmay404/sunday.git /home/sirius/apps/sunday
cd /home/sirius/apps/sunday
chmod +x scripts/install_pi.sh
./scripts/install_pi.sh
```

Then edit:

```bash
nano /home/sirius/apps/sunday/.env
```

At minimum set:

- `TELEGRAM_API_TOKEN`
- `TELEGRAM_CHAT_ID`
- `GOOGLE_API_KEY` or `GROQ_API_KEY` if you want cloud fallback
- `OLLAMA_MODEL` if you are running Ollama on the Pi

## Service commands

```bash
sudo systemctl status sunday-api.service
sudo systemctl restart sunday-api.service
sudo systemctl stop sunday-api.service
sudo journalctl -u sunday-api.service -n 200 --no-pager
```

## Notes

- `gemma4:e2b` may still be slow on a Pi 4. If that happens, keep the Pi as the always-on API node and use a cloud chat model or a smaller Ollama model.
- If you want Telegram webhook mode on the Pi, point `TELEGRAM_WEBHOOK_BASE_URL` at a public HTTPS tunnel or domain and set `TELEGRAM_TRANSPORT=webhook`.
