#!/usr/bin/env python3
"""
EngelsizRota · YOLO sunucusu
============================

Herhangi bir bilgisayarda (NVIDIA GPU → CUDA, MacBook → Apple GPU/MPS, yoksa CPU) çalışır ve
EngelsizRota web sayfasına WebSocket ile engel tespiti gönderir.

Varsayılan model: YOLOE-26 (açık sözcüklü / open-vocabulary). Eğitim gerektirmeden yolda karşılaşılan
33 engel türünü (merdiven, bordür, çukur/bozuk zemin, koni, bariyer, direk, araç, insan…) tanır ve
her nesnenin dış hatlarını (segmentasyon maskesi) da verir. İlk açılışta bu liste modele "gömülür" ve
engelsizrota-yoloe.pt olarak kaydedilir; sonraki açılışlar internetsiz çalışır.

Çalıştırma:
    python server.py                         # YOLOE-26s + EngelsizRota engel listesi (önerilen)
    python server.py --base yoloe-26m-seg.pt --model engelsizrota-yoloe-m.pt   # daha doğru, daha yavaş
    python server.py --model yolov8n.pt      # klasik YOLOv8 (80 COCO sınıfı)
    python server.py --model best.pt         # kendi eğittiğiniz model
    python server.py --source "http://deneyap.local:81/stream"   # Deneyap kamerasını sunucu okur
    python server.py --model ../models/engelsizrota-yoloe-n.onnx  # Raspberry Pi: hafif ONNX nano (CPU)
Sonra tarayıcıda:  http://localhost:8000
"""
from __future__ import annotations

import argparse
import asyncio
import json
import socket
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# Yolda karşılaşılan engeller: model sorgusu (İngilizce) → (Türkçe etiket, haritadaki engel türü)
# Aynı engel için birden fazla ifade kullanmak açık sözcüklü modelde tespiti belirgin şekilde artırır.
# ---------------------------------------------------------------------------
OBSTACLES: dict[str, tuple[str, str]] = {
    "person": ("İnsan", "kalabalik"),
    "bicycle": ("Bisiklet", "arac_gecisi"),
    "motorcycle": ("Motosiklet", "arac_gecisi"),
    "car": ("Araç", "arac_gecisi"),
    "bus": ("Otobüs", "arac_gecisi"),
    "truck": ("Kamyon", "arac_gecisi"),
    "electric scooter": ("Elektrikli scooter", "arac_gecisi"),
    "stairs": ("Merdiven", "basamak"),
    "staircase": ("Merdiven", "basamak"),
    "steps": ("Basamak", "basamak"),
    "curb": ("Bordür", "basamak"),
    "damaged road": ("Bozuk zemin / çukur", "cukur"),
    "pothole": ("Çukur", "cukur"),
    "broken pavement": ("Bozuk kaldırım", "cukur"),
    "puddle": ("Su birikintisi", "cukur"),
    "open manhole": ("Açık rögar", "cukur"),
    "traffic cone": ("Trafik konisi", "yol_calismasi"),
    "road barrier": ("Bariyer", "yol_calismasi"),
    "plastic barrier": ("Bariyer", "yol_calismasi"),
    "barricade": ("Barikat", "yol_calismasi"),
    "construction fence": ("İnşaat çiti", "yol_calismasi"),
    "pole": ("Direk", "direk"),
    "bollard": ("Bariyer direği", "direk"),
    "street lamp": ("Sokak lambası", "direk"),
    "traffic sign": ("Trafik levhası", "direk"),
    "traffic light": ("Trafik ışığı", "direk"),
    "tree": ("Ağaç", "direk"),
    "bench": ("Bank", "direk"),
    "trash can": ("Çöp kutusu", "direk"),
    "fire hydrant": ("Yangın musluğu", "direk"),
    "dog": ("Köpek", "direk"),
    "chair": ("Sandalye", "direk"),
    "table": ("Masa", "direk"),
}
VOCAB = list(OBSTACLES.keys())

# Klasik COCO modeli ve kendi eğitilen modeller için ek adlar
EXTRA_LABELS = {
    "backpack": ("Çanta", "direk"), "suitcase": ("Valiz / Kutu", "direk"), "potted plant": ("Saksı", "direk"),
    "stop sign": ("Dur levhası", "direk"), "parking meter": ("Parkmetre", "direk"),
    "stair": ("Merdiven", "basamak"), "step": ("Basamak", "basamak"), "kerb": ("Bordür", "basamak"),
    "basamak": ("Basamak", "basamak"), "merdiven": ("Merdiven", "basamak"), "bordur": ("Bordür", "basamak"),
    "hole": ("Çukur", "cukur"), "crack": ("Bozuk zemin", "cukur"), "cukur": ("Çukur", "cukur"),
    "cone": ("Trafik konisi", "yol_calismasi"), "barrier": ("Bariyer", "yol_calismasi"),
    "construction": ("Yol çalışması", "yol_calismasi"), "yol_calismasi": ("Yol çalışması", "yol_calismasi"),
    "direk": ("Direk", "direk"),
}

# Sabit sokak eşyaları yalnızca YAKINDAYSA sesli uyarı verir (uzaktaki levha/ağaç için konuşmasın)
QUIET_UNLESS_CLOSE = {"pole", "bollard", "street lamp", "traffic sign", "traffic light", "tree", "bench",
                      "trash can", "fire hydrant", "chair", "table", "potted plant", "stop sign", "parking meter"}


def label_for(cls_name: str) -> tuple[str, str]:
    key = cls_name.strip().lower()
    return OBSTACLES.get(key) or EXTRA_LABELS.get(key) or (cls_name, "direk")


# ---------------------------------------------------------------------------
# Donanım seçimi: NVIDIA (CUDA) → Apple (MPS) → CPU
# ---------------------------------------------------------------------------
def host_label() -> str:
    """Sunucunun çalıştığı cihaz: Raspberry Pi modeli veya işletim sistemi · bilgisayar adı."""
    try:
        model = Path("/proc/device-tree/model").read_text(errors="ignore").strip("\x00 \n")
        if model:
            return model
    except OSError:
        pass
    import platform
    name = {"Darwin": "macOS", "Windows": "Windows", "Linux": "Linux"}.get(platform.system(), platform.system())
    return f"{name} · {platform.node()}"


def pick_device(requested: str) -> str:
    import torch
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda:0"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def device_label(device: str) -> str:
    import torch
    if device.startswith("cuda"):
        return "GPU (CUDA): " + torch.cuda.get_device_name(0)
    if device == "mps":
        return "GPU (Apple MPS)"
    return "CPU"


def prepare_model(model_path: str, base: str) -> str:
    """engelsizrota-yoloe*.pt yoksa: YOLOE tabanını indir, engel listesini göm, kaydet (bir kez, internet gerekir)."""
    p = Path(model_path)
    if p.exists() or not p.name.startswith("engelsizrota-yoloe"):
        return model_path
    from ultralytics import YOLOE
    print(f"İlk kurulum: {base} indiriliyor ve {len(VOCAB)} engel türü modele gömülüyor…")
    print("(Bir kez metin kodlayıcı da indirilir, yaklaşık 250 MB. Sonraki açılışlar internetsiz çalışır.)")
    m = YOLOE(base)
    m.set_classes(VOCAB)
    m.save(str(p))
    print(f"Kaydedildi: {p}")
    return model_path


def mask_polygon(poly_px: np.ndarray, w: int, h: int, max_pts: int = 40) -> list | None:
    if poly_px is None or len(poly_px) < 3:
        return None
    cnt = poly_px.reshape(-1, 1, 2).astype(np.float32)
    eps = 0.004 * cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2)
    while len(approx) > max_pts:
        eps *= 1.6
        approx = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2)
    if len(approx) < 3:
        return None
    return [[round(float(x) / w, 4), round(float(y) / h, 4)] for x, y in approx]


class Detector:
    """Modeli bir kez yükler; aynı anda tek çıkarım yapar (GPU için güvenli)."""

    def __init__(self, model_path: str, device: str, conf: float, imgsz: int):
        self.model = YOLO(model_path)
        self.kind = type(self.model).__name__  # YOLO / YOLOE / YOLOWorld
        self.n_classes = len(self.model.names)
        self.device, self.conf, self.imgsz = device, conf, imgsz
        self.lock = threading.Lock()
        self.model.predict(np.zeros((480, 640, 3), np.uint8), device=device, imgsz=imgsz, verbose=False)  # ısınma

    def __call__(self, img: np.ndarray) -> tuple[list[dict], float]:
        with self.lock:
            t0 = time.perf_counter()
            res = self.model.predict(img, device=self.device, conf=self.conf, imgsz=self.imgsz, verbose=False)[0]
            ms = (time.perf_counter() - t0) * 1000
        h, w = img.shape[:2]
        polys = res.masks.xy if getattr(res, "masks", None) is not None else None
        dets = []
        if res.boxes is not None:
            for i, box in enumerate(res.boxes):
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cls_name = res.names[int(box.cls[0])]
                tr, haz = label_for(cls_name)
                nx, ny, nw, nh = x1 / w, y1 / h, (x2 - x1) / w, (y2 - y1) / h
                cx = nx + nw / 2
                clock = "Saat 11" if cx < 0.38 else ("Saat 1" if cx > 0.62 else "Saat 12")
                d = {"cls": cls_name, "label": tr, "type": haz, "conf": round(float(box.conf[0]), 3),
                     "bbox": [round(nx, 4), round(ny, 4), round(nw, 4), round(nh, 4)],
                     "clock": clock, "level": "crit" if (nh > 0.48 or (y2 / h > 0.92 and nw > 0.3)) else "warn"}
                if polys is not None and i < len(polys):
                    poly = mask_polygon(polys[i], w, h)
                    if poly:
                        d["poly"] = poly
                dets.append(d)
        dets.sort(key=lambda d: (d["level"] != "crit", -(d["bbox"][2] * d["bbox"][3])))  # önce yakın, sonra büyük
        return dets, ms


class AlertState:
    """Sesli uyarıyı seçer; haritaya işlemek için aynı engelin art arda 3 karede görülmesini bekler."""

    def __init__(self, map_conf: float):
        self.type, self.n, self.map_conf = None, 0, map_conf

    def payload(self, dets: list[dict], ms: float) -> dict:
        alert = None
        speakable = [d for d in dets if d["level"] == "crit" or d["cls"].lower() not in QUIET_UNLESS_CLOSE]
        if speakable:
            top = speakable[0]
            persons = sum(1 for d in dets if d["cls"] == "person")
            text = f'{top["clock"]} yönünde {top["label"]} algılandı' + (", çok yakın!" if top["level"] == "crit" else "")
            cand = top["type"]
            if top["cls"] == "person":
                cand = "kalabalik" if persons >= 3 else None
                if persons >= 3:
                    text = f'{top["clock"]} yönünde kalabalık, {persons} kişi'
            if cand and (top["level"] == "crit" or cand in ("kalabalik", "cukur", "basamak", "yol_calismasi")):
                self.n = self.n + 1 if self.type == cand else 1
                self.type = cand
            else:
                self.type, self.n = None, 0
            ok = self.n >= 3 and top["conf"] >= self.map_conf
            alert = {"level": top["level"], "text": text, "autoHazard": cand if ok else None,
                     "conf": top["conf"], "mapOk": ok}
        else:
            self.type, self.n = None, 0
        return {"type": "detections", "detections": dets, "alert": alert, "infer_ms": round(ms, 1)}


# ---------------------------------------------------------------------------
# İsteğe bağlı sunucu kamerası (--source): okuma + yayın
# ---------------------------------------------------------------------------
class CameraSource:
    def __init__(self, source: str, detector: Detector, loop: asyncio.AbstractEventLoop, map_conf: float):
        self.source = int(source) if source.isdigit() else source
        self.detector, self.loop = detector, loop
        self.frame, self.jpeg = None, None
        self.lock = threading.Lock()
        self.subscribers: set[asyncio.Queue] = set()
        self.state = AlertState(map_conf)
        self.running = True
        threading.Thread(target=self._read_loop, daemon=True).start()
        threading.Thread(target=self._detect_loop, daemon=True).start()

    def _read_loop(self):
        while self.running:
            cap = cv2.VideoCapture(self.source)
            if not cap.isOpened():
                print(f"[kamera] {self.source} açılamadı, 3 sn sonra tekrar denenecek…")
                time.sleep(3)
                continue
            print(f"[kamera] {self.source} açıldı")
            while self.running:
                ok, img = cap.read()
                if not ok:
                    print("[kamera] görüntü kesildi, yeniden bağlanılıyor…")
                    break
                ok2, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
                with self.lock:
                    self.frame = img
                    if ok2:
                        self.jpeg = buf.tobytes()
            cap.release()
            time.sleep(1)

    def _detect_loop(self):
        last = None
        while self.running:
            with self.lock:
                img = self.frame
            if img is None or img is last:
                time.sleep(0.01)
                continue
            last = img
            dets, ms = self.detector(img)
            msg = json.dumps(self.state.payload(dets, ms), ensure_ascii=False)
            for q in list(self.subscribers):
                self.loop.call_soon_threadsafe(_put_latest, q, msg)

    def latest_jpeg(self):
        with self.lock:
            return self.jpeg


def _put_latest(q: asyncio.Queue, item):
    if q.full():
        try:
            q.get_nowait()
        except asyncio.QueueEmpty:
            pass
    q.put_nowait(item)


# ---------------------------------------------------------------------------
# Web uygulaması
# ---------------------------------------------------------------------------
def create_app(args) -> FastAPI:
    page = Path(__file__).resolve().parent.parent / "index.html"
    state: dict = {}

    @asynccontextmanager
    async def lifespan(_app):
        device = pick_device(args.device)
        state["device_label"] = device_label(device)
        state["host"] = host_label()
        model_path = prepare_model(args.model, args.base)
        print(f"Model yükleniyor: {model_path} → {state['device_label']}")
        state["detector"] = Detector(model_path, device, args.conf, args.imgsz)
        state["camera"] = (CameraSource(args.source, state["detector"], asyncio.get_running_loop(), args.map_conf)
                           if args.source else None)
        print_banner(args, state["device_label"], state["detector"])
        yield
        if state.get("camera"):
            state["camera"].running = False

    app = FastAPI(title="EngelsizRota YOLO sunucusu", lifespan=lifespan)
    for folder in ("models", "qr"):  # tarayıcı içi YOLOE modelleri (ONNX) ve QR kodu
        d = page.parent / folder
        if d.is_dir():
            app.mount(f"/{folder}", StaticFiles(directory=d), name=folder)

    @app.get("/")
    async def index():
        if page.exists():
            return FileResponse(page, headers={"Cache-Control": "no-store"})
        return JSONResponse({"error": "index.html bulunamadı (server.py, index.html'in yanındaki yolo-server klasöründe olmalı)"}, 404)

    @app.get("/health")
    async def health():
        det = state.get("detector")
        return {"ok": True, "host": state.get("host"), "model": args.model, "kind": det.kind if det else None,
                "classes": det.n_classes if det else None, "device": state.get("device_label"),
                "source": args.source or "tarayıcı kareleri"}

    @app.get("/capture")
    async def capture():
        cam = state.get("camera")
        jpg = cam.latest_jpeg() if cam else None
        if not jpg:
            return Response(status_code=404, content=b"kamera yok", headers={"Access-Control-Allow-Origin": "*"})
        return Response(jpg, media_type="image/jpeg", headers={"Access-Control-Allow-Origin": "*", "Cache-Control": "no-store"})

    @app.get("/stream")
    async def stream():
        cam = state.get("camera")
        if not cam:
            return Response(status_code=404, content=b"--source verilmedi", headers={"Access-Control-Allow-Origin": "*"})

        async def gen():
            last = None
            while True:
                jpg = cam.latest_jpeg()
                if jpg is not None and jpg is not last:
                    last = jpg
                    yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n"
                await asyncio.sleep(1 / 20)

        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame",
                                 headers={"Access-Control-Allow-Origin": "*", "Cache-Control": "no-store"})

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket):
        await ws.accept()
        detector: Detector = state["detector"]
        cam: CameraSource | None = state.get("camera")
        loop = asyncio.get_running_loop()
        alert_state = AlertState(args.map_conf)
        latest = {"frame": None, "t": 0.0}
        new_frame = asyncio.Event()
        cam_q: asyncio.Queue = asyncio.Queue(maxsize=1)
        if cam:
            cam.subscribers.add(cam_q)
        await ws.send_text(json.dumps({"type": "hello", "host": state.get("host"), "model": Path(args.model).name, "kind": detector.kind,
                                       "classes": detector.n_classes, "device": state["device_label"],
                                       "source": args.source or "browser"}, ensure_ascii=False))

        async def reader():
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    raise WebSocketDisconnect()
                data = msg.get("bytes")
                if data:  # tarayıcıdan JPEG kare
                    latest["frame"], latest["t"] = data, time.time()
                    new_frame.set()

        async def worker():
            while True:
                await new_frame.wait()
                new_frame.clear()
                data, latest["frame"] = latest["frame"], None
                if not data:
                    continue
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    continue
                dets, ms = await loop.run_in_executor(None, detector, img)
                await ws.send_text(json.dumps(alert_state.payload(dets, ms), ensure_ascii=False))

        async def forward_camera():
            while True:
                msg = await cam_q.get()
                if time.time() - latest["t"] > 2:  # tarayıcı kare göndermiyorsa sunucu kamerasını yayınla
                    await ws.send_text(msg)

        tasks = [asyncio.create_task(reader()), asyncio.create_task(worker())]
        if cam:
            tasks.append(asyncio.create_task(forward_camera()))
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
            for t in done:
                t.result()
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            for t in tasks:
                t.cancel()
            if cam:
                cam.subscribers.discard(cam_q)

    return app


def lan_ip() -> str | None:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))  # paket gönderilmez; yalnızca yerel IP'yi öğrenmek için
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return None


def print_banner(args, dev_label: str, det: Detector):
    ip = lan_ip()
    print("\n" + "=" * 66)
    print(" EngelsizRota · YOLO sunucusu hazır")
    print(f"  Model  : {args.model}  ({det.kind}, {det.n_classes} sınıf)")
    print(f"  Cihaz  : {host_label()}")
    print(f"  Donanım: {dev_label}")
    print(f"  Kaynak : {args.source or 'tarayıcıdan gelen kareler'}")
    print(f"  Bu bilgisayarda : http://localhost:{args.port}   (WebSocket: ws://localhost:{args.port}/ws)")
    if ip:
        print(f"  Aynı ağdaki cihazlar: http://{ip}:{args.port}   (WebSocket: ws://{ip}:{args.port}/ws)")
    if args.source:
        print(f"  Kamera akışı : http://localhost:{args.port}/stream")
    print("=" * 66 + "\n")


def main():
    ap = argparse.ArgumentParser(description="EngelsizRota YOLO sunucusu")
    ap.add_argument("--model", default="engelsizrota-yoloe.pt",
                    help="engelsizrota-yoloe.pt (varsayılan, ilk açılışta oluşturulur) | yolov8n.pt | best.pt …")
    ap.add_argument("--base", default="yoloe-26s-seg.pt", help="engelsizrota-yoloe için temel: yoloe-26n/s/m/l-seg.pt")
    ap.add_argument("--device", default="auto", help="auto | cuda:0 | mps | cpu")
    ap.add_argument("--conf", type=float, default=0.2, help="tespit eşiği (açık sözcüklü modelde 0.2 önerilir)")
    ap.add_argument("--map-conf", type=float, default=0.35, help="haritaya otomatik işleme için en düşük güven")
    ap.add_argument("--imgsz", type=int, default=640, help="model giriş boyutu")
    ap.add_argument("--source", default=None, help="isteğe bağlı: 0 (webcam) veya Deneyap URL'si")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    uvicorn.run(create_app(args), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
