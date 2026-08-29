#!/usr/bin/env bash
set -euo pipefail

APP_DIR="${APP_DIR:-/home/sirius/apps/sunday}"
REPO_URL="${REPO_URL:-https://github.com/chinmay404/sunday.git}"
BRANCH="${BRANCH:-main}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
INSTALL_OLLAMA="${INSTALL_OLLAMA:-false}"
INSTALL_SYSTEM_SERVICE="${INSTALL_SYSTEM_SERVICE:-true}"

echo "[1/7] Installing OS packages"
sudo apt-get update
sudo apt-get install -y \
  git \
  curl \
  ffmpeg \
  build-essential \
  python3 \
  python3-venv \
  python3-pip \
  portaudio19-dev \
  libportaudio2

echo "[2/7] Cloning or updating repo"
mkdir -p "$(dirname "$APP_DIR")"
if [ ! -d "$APP_DIR/.git" ]; then
  git clone --branch "$BRANCH" "$REPO_URL" "$APP_DIR"
else
  git -C "$APP_DIR" fetch origin
  git -C "$APP_DIR" checkout "$BRANCH"
  git -C "$APP_DIR" pull --ff-only origin "$BRANCH"
fi

cd "$APP_DIR"

echo "[3/7] Creating Python environment"
"$PYTHON_BIN" -m venv env
source env/bin/activate

echo "[4/7] Installing Python dependencies"
python -m pip install --upgrade pip wheel "setuptools<81"
pip install -r requirement.txt

echo "[5/7] Preparing config"
if [ ! -f .env ]; then
  cp .env.pi.example .env
fi
mkdir -p llm/config
if [ ! -f llm/config/brain.json ]; then
  cp llm/config/brain.example.json llm/config/brain.json
fi

if [ "$INSTALL_OLLAMA" = "true" ] && ! command -v ollama >/dev/null 2>&1; then
  echo "[6/7] Installing Ollama"
  curl -fsSL https://ollama.com/install.sh | sh
else
  echo "[6/7] Skipping Ollama install"
fi

if [ "$INSTALL_SYSTEM_SERVICE" = "true" ]; then
  echo "[7/7] Installing systemd service"
  sudo cp deploy/systemd/sunday-api.service /etc/systemd/system/sunday-api.service
  sudo systemctl daemon-reload
  sudo systemctl enable sunday-api.service
  sudo systemctl restart sunday-api.service
  sudo systemctl status sunday-api.service --no-pager
else
  echo "[7/7] Skipping systemd service install"
fi

echo
echo "Sunday Pi install complete."
echo "Edit $APP_DIR/.env with your real keys, then restart with:"
echo "  sudo systemctl restart sunday-api.service"
