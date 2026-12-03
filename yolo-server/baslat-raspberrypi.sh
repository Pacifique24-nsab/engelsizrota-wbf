#!/bin/bash
# EngelsizRota YOLO sunucusu - Raspberry Pi (5 önerilir) - işlemci (CPU), hafif nano ONNX modeli
# Kullanım:  ./baslat-raspberrypi.sh            (tarayıcıdan gelen kareler)
#            ./baslat-raspberrypi.sh --source "http://deneyap.local:81/stream"   (Deneyap kamerası)
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  echo "[1/2] Python sanal ortamı oluşturuluyor… (gerekirse: sudo apt install -y python3-venv)"
  python3 -m venv .venv && source .venv/bin/activate
  python -m pip install --upgrade pip
  echo "[2/2] PyTorch (CPU), YOLO, ONNX Runtime ve sunucu paketleri kuruluyor… (birkaç dakika)"
  pip install torch torchvision && pip install -r requirements.txt onnxruntime
else
  source .venv/bin/activate
fi
echo "Bu Pi'nin adresi: http://$(hostname).local:8000"
python server.py --model ../models/engelsizrota-yoloe-n.onnx "$@"
