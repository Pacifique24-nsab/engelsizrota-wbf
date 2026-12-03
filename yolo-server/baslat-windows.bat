@echo off
REM EngelsizRota YOLO sunucusu - Windows (NVIDIA GPU varsa CUDA, yoksa CPU)
cd /d "%~dp0"
if not exist .venv (
  echo [1/3] Python sanal ortami olusturuluyor...
  py -3.12 -m venv .venv || python -m venv .venv
  call .venv\Scripts\activate
  python -m pip install --upgrade pip
  echo [2/3] PyTorch kuruluyor - NVIDIA GPU icin CUDA surumu...
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
  echo [3/3] YOLO ve sunucu paketleri kuruluyor...
  pip install -r requirements.txt
) else (
  call .venv\Scripts\activate
)
python -c "import torch; print('GPU (CUDA) hazir:', torch.cuda.is_available())"
python server.py %*
pause
