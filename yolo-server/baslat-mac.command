#!/bin/bash
# EngelsizRota YOLO sunucusu - macOS (Apple GPU / MPS)
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  echo "[1/2] Python sanal ortamı oluşturuluyor…"
  python3 -m venv .venv && source .venv/bin/activate
  python -m pip install --upgrade pip
  echo "[2/2] PyTorch, YOLOv8 ve sunucu paketleri kuruluyor…"
  pip install torch torchvision && pip install -r requirements.txt
else
  source .venv/bin/activate
fi
python server.py "$@"
