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

Füzyon (deneysel, ikiz sürüm): sayfada "YOLO sunucusu · Füzyon" seçilince aynı kare hem YOLOE'ye hem
YOLOv8'e (80 COCO sınıfı) verilir; iki modelin kutuları Weighted Boxes Fusion (WBF) ile birleştirilir.
  - Ortak sınıflar (insan, araç, bisiklet, köpek, bank, trafik ışığı…): aynı nesneyi gösteren kutular
    güvenle ağırlıklı ortalanır; yalnızca bir modelin bulduğu kutu da kaybolmaz (güveni yarıya inmez).
  - Yalnızca YOLOE'nin tanıdıkları (merdiven, bordür, çukur, koni, bariyer…) olduğu gibi geçer.
  - Yalnızca YOLOv8'in tanıdıkları (çanta, valiz, saksı, şemsiye, kedi…) listeye eklenir.
GPU'lu bilgisayarda YOLOv8 açılışta arka planda yüklenir (ilk sefer ~22 MB iner); Raspberry Pi'de yalnızca
füzyon seçilirse yüklenir. Füzyon seçilmediği sürece sunucu tam olarak eskisi gibi çalışır.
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
    "handbag": ("Çanta", "direk"), "umbrella": ("Şemsiye", "direk"), "cat": ("Kedi", "direk"),
    "skateboard": ("Kaykay", "direk"),
}

# Füzyon: YOLOv8 (COCO) sınıfı → ortak ad. Ortak ad YOLOE listesinde varsa iki modelin kutuları WBF ile
# birleşir; yoksa (çanta, valiz, saksı…) yalnızca YOLOv8'in kattığı yeni engel türü olarak geçer.
# Yolla ilgisiz COCO sınıfları (pizza, diş fırçası…) füzyona hiç alınmaz.
FUSION_COCO = {
    "person": "person", "bicycle": "bicycle", "car": "car", "motorcycle": "motorcycle", "bus": "bus",
    "truck": "truck", "traffic light": "traffic light", "fire hydrant": "fire hydrant",
    "stop sign": "traffic sign", "bench": "bench", "dog": "dog", "chair": "chair", "dining table": "table",
    "parking meter": "parking meter", "cat": "cat", "backpack": "backpack", "umbrella": "umbrella",
    "handbag": "handbag", "suitcase": "suitcase", "potted plant": "potted plant", "skateboard": "skateboard",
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


def make_det(cls_name: str, conf: float, x1: float, y1: float, x2: float, y2: float) -> dict:
    """Normalize (0–1) köşe koordinatlarından sayfanın beklediği tespit kaydını üretir."""
    tr, haz = label_for(cls_name)
    nx, ny, nw, nh = x1, y1, x2 - x1, y2 - y1
    cx = nx + nw / 2
    clock = "Saat 11" if cx < 0.38 else ("Saat 1" if cx > 0.62 else "Saat 12")
    return {"cls": cls_name, "label": tr, "type": haz, "conf": round(float(conf), 3),
            "bbox": [round(nx, 4), round(ny, 4), round(nw, 4), round(nh, 4)],
            "clock": clock, "level": "crit" if (nh > 0.48 or (y2 > 0.92 and nw > 0.3)) else "warn"}


def sort_dets(dets: list[dict]) -> list[dict]:
    dets.sort(key=lambda d: (d["level"] != "crit", -(d["bbox"][2] * d["bbox"][3])))  # önce yakın, sonra büyük
    return dets


class Detector:
    """Modeli bir kez yükler; aynı anda tek çıkarım yapar (GPU için güvenli)."""

    def __init__(self, model_path: str, device: str, conf: float, imgsz: int):
        self.model = YOLO(model_path)
        self.kind = type(self.model).__name__  # YOLO / YOLOE / YOLOWorld
        self.n_classes = len(self.model.names)
        self.device, self.conf, self.imgsz = device, conf, imgsz
        self.lock = threading.Lock()  # GPU kilidi — füzyon modeli de aynı kilidi kullanır
        self.model.predict(np.zeros((480, 640, 3), np.uint8), device=device, imgsz=imgsz, verbose=False)  # ısınma

    def raw(self, img: np.ndarray) -> tuple[list[tuple], float]:
        """[(sınıf, güven, x1, y1, x2, y2 normalize, dış hat|None), …] ve süre (ms)."""
        with self.lock:
            t0 = time.perf_counter()
            res = self.model.predict(img, device=self.device, conf=self.conf, imgsz=self.imgsz, verbose=False)[0]
            ms = (time.perf_counter() - t0) * 1000
        h, w = img.shape[:2]
        polys = res.masks.xy if getattr(res, "masks", None) is not None else None
        out = []
        if res.boxes is not None:
            for i, box in enumerate(res.boxes):
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                poly = mask_polygon(polys[i], w, h) if polys is not None and i < len(polys) else None
                out.append((res.names[int(box.cls[0])], float(box.conf[0]), x1 / w, y1 / h, x2 / w, y2 / h, poly))
        return out, ms

    def __call__(self, img: np.ndarray) -> tuple[list[dict], float]:
        raw, ms = self.raw(img)
        dets = []
        for cls_name, conf, x1, y1, x2, y2, poly in raw:
            d = make_det(cls_name, conf, x1, y1, x2, y2)
            if poly:
                d["poly"] = poly
            dets.append(d)
        return sort_dets(dets), ms


# ---------------------------------------------------------------------------
# Füzyon: YOLOE + YOLOv8, Weighted Boxes Fusion (Solovyev vd., 2021)
# ---------------------------------------------------------------------------
def box_iou(a, b) -> float:
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def weighted_boxes_fusion(model_boxes: list[list[tuple]], iou_thr: float = 0.55) -> list[dict]:
    """WBF, eşit model ağırlıkları, conf_type='max' (ensemble_boxes ile aynı sonuç).

    model_boxes[m] = [(ortak_ad, güven, x1, y1, x2, y2, ek_bilgi), …]  (koordinatlar 0–1)
    Kutular güvene göre sıralanır; aynı addaki, IoU > iou_thr olan kümeye eklenir; küme kutusu
    güven ağırlıklı ortalamadır. Kümenin güveni = en yüksek üye güveni: yalnızca tek modelin
    bulduğu nesne cezalandırılmaz (füzyonun amacı: birinin kaçırdığını diğeri yakalasın).
    """
    items = sorted(((b, m) for m, boxes in enumerate(model_boxes) for b in boxes), key=lambda t: -t[0][1])
    clusters: list[dict] = []
    for b, m in items:
        key, score, coords = b[0], b[1], b[2:6]
        best, best_iou = None, iou_thr
        for c in clusters:
            if c["key"] == key:
                iou = box_iou(c["box"], coords)
                if iou > best_iou:
                    best, best_iou = c, iou
        if best is None:
            clusters.append({"key": key, "members": [(b, m)], "box": list(coords)})
        else:
            best["members"].append((b, m))
            ws = np.array([mb[1] for mb, _ in best["members"]])
            bs = np.array([mb[2:6] for mb, _ in best["members"]], dtype=float)
            best["box"] = ((bs * ws[:, None]).sum(0) / ws.sum()).tolist()
    for c in clusters:
        c["conf"] = max(mb[1] for mb, _ in c["members"])
        c["models"] = sorted({m for _, m in c["members"]})
    return clusters


class FusionEngine:
    """İkinci model (YOLOv8, COCO) — arka planda yüklenir; YOLOE ile aynı GPU kilidini paylaşır."""

    def __init__(self, primary: Detector, model_path: str, conf: float, iou_thr: float):
        self.primary, self.model_path, self.conf, self.iou_thr = primary, model_path, conf, iou_thr
        self.model, self.keep, self.state, self.error = None, None, "idle", None
        self._lock = threading.Lock()

    def info(self) -> dict:
        return {"state": self.state, "model": Path(self.model_path).name, "error": self.error}

    def ensure_loading(self):
        with self._lock:
            if self.state in ("loading", "ready"):
                return
            self.state, self.error = "loading", None
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        try:
            print(f"[füzyon] {self.model_path} yükleniyor (ilk sefer internetten iner, ~22 MB)…")
            m = YOLO(self.model_path)
            keep = [i for i, n in m.names.items() if n in FUSION_COCO]
            with self.primary.lock:
                m.predict(np.zeros((480, 640, 3), np.uint8), device=self.primary.device, imgsz=self.primary.imgsz,
                          classes=keep, verbose=False)  # ısınma
            self.model, self.keep, self.state = m, keep, "ready"
            print(f"[füzyon] hazır: YOLOE + {Path(self.model_path).name} (WBF, IoU {self.iou_thr})")
        except Exception as e:  # internet yok vb. — YOLOE tek başına çalışmaya devam eder
            self.state, self.error = "error", str(e)[:200]
            print(f"[füzyon] yüklenemedi: {e}")

    def __call__(self, img: np.ndarray) -> tuple[list[dict], float, dict]:
        e_raw, ms_e = self.primary.raw(img)
        stats = {"state": self.state, "ms_e": round(ms_e, 1)}
        if self.state != "ready":  # YOLOv8 henüz hazır değil: yalnızca YOLOE
            dets = []
            for cls_name, conf, x1, y1, x2, y2, poly in e_raw:
                d = make_det(cls_name, conf, x1, y1, x2, y2)
                d["src"] = "YOLOE"
                if poly:
                    d["poly"] = poly
                dets.append(d)
            return sort_dets(dets), ms_e, stats
        with self.primary.lock:
            t0 = time.perf_counter()
            res = self.model.predict(img, device=self.primary.device, conf=self.conf, imgsz=self.primary.imgsz,
                                     classes=self.keep, verbose=False)[0]
            ms_v = (time.perf_counter() - t0) * 1000
        h, w = img.shape[:2]
        v_boxes = []
        if res.boxes is not None:
            for box in res.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                key = FUSION_COCO.get(res.names[int(box.cls[0])])
                if key:
                    v_boxes.append((key, float(box.conf[0]), x1 / w, y1 / h, x2 / w, y2 / h, None))
        e_boxes = [(c.strip().lower(), s, x1, y1, x2, y2, poly) for c, s, x1, y1, x2, y2, poly in e_raw]
        dets = []
        for c in weighted_boxes_fusion([e_boxes, v_boxes], self.iou_thr):
            x1, y1, x2, y2 = c["box"]
            d = make_det(c["key"], c["conf"], x1, y1, x2, y2)
            d["src"] = "+".join(("YOLOE", "YOLOv8")[m] for m in c["models"])
            e_polys = [(mb[1], mb[6]) for mb, m in c["members"] if m == 0 and mb[6]]
            if e_polys:  # dış hat yalnızca YOLOE'den gelir (en güvenilir YOLOE üyesi)
                d["poly"] = max(e_polys, key=lambda t: t[0])[1]
            dets.append(d)
        stats.update(ms_v=round(ms_v, 1), n_e=len(e_boxes), n_v=len(v_boxes), n=len(dets),
                     agree=sum(1 for d in dets if "+" in d["src"]))
        return sort_dets(dets), ms_e + ms_v, stats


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
        state["fusion"] = FusionEngine(state["detector"], args.fusion_model, args.fusion_conf, args.fusion_iou)
        if device != "cpu" or args.fusion_preload:  # GPU'lu bilgisayar: füzyon modelini şimdiden hazırla
            state["fusion"].ensure_loading()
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
        fus = state.get("fusion")
        return {"ok": True, "host": state.get("host"), "model": args.model, "kind": det.kind if det else None,
                "classes": det.n_classes if det else None, "device": state.get("device_label"),
                "source": args.source or "tarayıcı kareleri", "fusion": fus.info() if fus else None}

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
        fusion: FusionEngine = state["fusion"]
        cam: CameraSource | None = state.get("camera")
        loop = asyncio.get_running_loop()
        alert_state = AlertState(args.map_conf)
        latest = {"frame": None, "t": 0.0}
        mode = {"fusion": False}  # bu bağlantı için: tek model (YOLOE) mi, füzyon mu
        new_frame = asyncio.Event()
        cam_q: asyncio.Queue = asyncio.Queue(maxsize=1)
        send_lock = asyncio.Lock()
        side_tasks: set[asyncio.Task] = set()
        if cam:
            cam.subscribers.add(cam_q)

        async def send(obj):
            async with send_lock:
                await ws.send_text(obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False))

        await send({"type": "hello", "host": state.get("host"), "model": Path(args.model).name, "kind": detector.kind,
                    "classes": detector.n_classes, "device": state["device_label"],
                    "source": args.source or "browser", "fusion": fusion.info()})

        async def report_fusion():  # yükleniyor → hazır / hata durumunu sayfaya bildir
            last = None
            try:
                while mode["fusion"]:
                    info = fusion.info()
                    if info != last:
                        await send({"type": "fusion", **info})
                        last = info
                    if info["state"] in ("ready", "error"):
                        return
                    await asyncio.sleep(0.5)
            except Exception:
                pass

        async def reader():
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    raise WebSocketDisconnect()
                data = msg.get("bytes")
                if data:  # tarayıcıdan JPEG kare
                    latest["frame"], latest["t"] = data, time.time()
                    new_frame.set()
                elif msg.get("text"):  # {"type":"mode","mode":"fusion"|"single"}
                    try:
                        cmd = json.loads(msg["text"])
                    except ValueError:
                        continue
                    if cmd.get("type") == "mode":
                        mode["fusion"] = cmd.get("mode") == "fusion"
                        if mode["fusion"]:
                            fusion.ensure_loading()
                            t = asyncio.create_task(report_fusion())
                            side_tasks.add(t)
                            t.add_done_callback(side_tasks.discard)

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
                if mode["fusion"]:
                    dets, ms, stats = await loop.run_in_executor(None, fusion, img)
                    payload = alert_state.payload(dets, ms)
                    payload["fusion"] = stats
                else:
                    dets, ms = await loop.run_in_executor(None, detector, img)
                    payload = alert_state.payload(dets, ms)
                await send(payload)

        async def forward_camera():
            while True:
                msg = await cam_q.get()
                if time.time() - latest["t"] > 2:  # tarayıcı kare göndermiyorsa sunucu kamerasını yayınla
                    await send(msg)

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
            for t in tasks + list(side_tasks):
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
    print(f"  Füzyon : YOLOE + {args.fusion_model} (WBF) — sayfada \"Füzyon\" seçilince kullanılır")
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
    ap.add_argument("--fusion-model", default="yolov8s.pt", help="füzyonun ikinci modeli (COCO): yolov8s.pt | yolov8m.pt …")
    ap.add_argument("--fusion-conf", type=float, default=0.35, help="ikinci modelin tespit eşiği")
    ap.add_argument("--fusion-iou", type=float, default=0.55, help="WBF kutu eşleştirme IoU eşiği")
    ap.add_argument("--fusion-preload", action="store_true", help="CPU'da da füzyon modelini açılışta yükle")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    uvicorn.run(create_app(args), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
