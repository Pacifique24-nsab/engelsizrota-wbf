# YOLO sunucusu

EngelsizRota sayfasına güçlü engel tespiti sağlayan küçük Python sunucusu. **Herhangi bir bilgisayarda** çalışır:
NVIDIA ekran kartı varsa **GPU (CUDA)**, MacBook'ta **Apple GPU (MPS)**, ikisi de yoksa **CPU** — kendisi seçer.

```
Tarayıcı (bilgisayarın kamerası)  ──JPEG kareler──▶  server.py (YOLOE, GPU)  ──tespit + dış hat──▶  HUD + sesli uyarı + harita
```

## Model: YOLOE-26 + EngelsizRota engel listesi
Varsayılan model **YOLOE-26** (Ultralytics, açık sözcüklü / open-vocabulary). Eğitim gerektirmeden yolda karşılaşılan
**33 engel türünü** tanır ve her nesnenin **dış hattını (segmentasyon)** verir:

| Grup | Türler |
|---|---|
| Basamak | merdiven, basamak, bordür |
| Çukur / zemin | çukur, bozuk zemin, bozuk kaldırım, su birikintisi, açık rögar |
| Yol çalışması | trafik konisi, bariyer, barikat, inşaat çiti |
| Kaldırım nesneleri | direk, bariyer direği, sokak lambası, trafik levhası/ışığı, ağaç, bank, çöp kutusu, yangın musluğu, sandalye, masa, köpek |
| Hareketli | insan (3+ kişi = kalabalık), bisiklet, motosiklet, elektrikli scooter, araç, otobüs, kamyon |

İlk açılışta model indirilir ve bu liste modele gömülerek `engelsizrota-yoloe.pt` kaydedilir
(bir kez internet gerekir: ~30 MB model + ~250 MB metin kodlayıcı). **Sonraki açılışlar internetsiz çalışır** —
yarışmadan önce evde bir kez çalıştırın.

Sabit sokak eşyaları (levha, ağaç, lamba…) yalnızca **yakındaysa** sesli uyarı verir; uzaktakiler sadece kutu olarak görünür.

## 1. Kurulum ve çalıştırma
**Windows:** [Python 3.12](https://www.python.org/downloads/) kurun ("Add python.exe to PATH" işaretli), sonra
`yolo-server` klasöründeki **`baslat-windows.bat`** dosyasına çift tıklayın. İlk açılışta paketleri kurar (birkaç dakika).
NVIDIA kartı olan bilgisayarda pencerede `GPU (CUDA) hazir: True` yazmalı; `False` ise NVIDIA sürücüsünü güncelleyin
veya PyTorch komutunu [pytorch.org](https://pytorch.org/get-started/locally/) seçicisinden alın. Güvenlik Duvarı sorarsa
**Özel ağlar** için izin verin.

**macOS:** `yolo-server` klasöründeki **`baslat-mac.command`** dosyasına çift tıklayın (veya Terminal'de `./baslat-mac.command`).

**Raspberry Pi:** aşağıdaki *Raspberry Pi* bölümüne bakın (`baslat-raspberrypi.sh`).

**Elle:** `pip install torch torchvision` → `pip install -r requirements.txt` → `python server.py`

## 2. Sayfada kullanma
1. Sunucunun çalıştığı bilgisayarda **http://localhost:8000** açın.
2. **Kamera kaynağı:** "Bu cihazın kamerası" → kamerayı seçin → **▶ Kamerayı başlat**.
3. **Aktif ML / AI Motoru:** "YOLO sunucusu (YOLOE · 33 engel türü + dış hat)" → **Sunucuya Bağlan**.
4. Model kutusunda **YOLOE · GPU** (veya CPU) ve üst köşede saniyedeki tespit sayısı görünür.

GitHub Pages bağlantısından da aynı bilgisayardaki sunucuya `ws://localhost:8000/ws` ile bağlanılabilir;
Chrome "yerel ağ / bu cihaz" izni sorarsa **İzin ver**.

## 3. Seçenekler
| Komut | Ne yapar |
|---|---|
| `python server.py` | YOLOE-26s + engel listesi (önerilen başlangıç) |
| `python server.py --base yoloe-26m-seg.pt --model engelsizrota-yoloe-m.pt` | Daha doğru, daha yavaş (GPU'lu bilgisayar için) |
| `python server.py --base yoloe-26n-seg.pt --model engelsizrota-yoloe-n.pt` | En hızlı (GPU'suz bilgisayar için) |
| `python server.py --model yolov8n.pt` | Klasik YOLOv8 (80 COCO sınıfı, dış hat yok) |
| `python server.py --model best.pt` | Kendi eğittiğiniz model (stairs, pothole, curb, cone… adları otomatik Türkçeleşir) |
| `python server.py --source "http://deneyap.local:81/stream"` | Deneyap kamerasını sunucu okur; tespitleri yayınlar, görüntüyü `/stream`'den verir |
| `python server.py --conf 0.25 --map-conf 0.4` | Tespit / haritaya işleme eşikleri |

Listeyi değiştirmek için `server.py` içindeki `OBSTACLES` sözlüğüne İngilizce ifade + Türkçe etiket ekleyin,
`engelsizrota-yoloe.pt` dosyasını silin ve sunucuyu yeniden başlatın.

Adresler: `/` uygulama · `/ws` WebSocket · `/health` durum · `/stream`, `/capture` sunucu kamerası (yalnızca `--source` ile).

## Füzyon (deneysel, yalnızca ikiz sürüm)
Sayfada **YOLO sunucusu · Füzyon (YOLOE + YOLOv8 · WBF)** seçilince her kare iki modelden geçer ve kutular
Weighted Boxes Fusion (Solovyev vd., 2021; eşit ağırlık, `conf_type='max'`, IoU 0.55) ile birleştirilir.
Ek paket gerekmez (WBF sunucunun içinde; `ensemble_boxes` kütüphanesiyle aynı sonucu verdiği test edildi).

| Seçenek | Varsayılan | Açıklama |
|---|---|---|
| `--fusion-model` | `yolov8s.pt` | ikinci model (COCO); `yolov8m.pt` daha doğru, daha yavaş |
| `--fusion-conf` | `0.35` | ikinci modelin tespit eşiği |
| `--fusion-iou` | `0.55` | WBF eşleştirme eşiği |
| `--fusion-preload` | kapalı | CPU'da da ikinci modeli açılışta yükle (GPU'da zaten otomatik) |

**Sunumdan önceki gece:** sunucuyu internet varken bir kez çalıştırın; `yolov8s.pt` bu klasöre iner ve sonra internetsiz çalışır.

## Raspberry Pi
Aynı sunucu Raspberry Pi'de (Pi 5 önerilir, 64-bit Raspberry Pi OS) çalışır; GPU olmadığı için hafif **nano ONNX**
modelini kullanır (`../models/engelsizrota-yoloe-n.onnx`, internetsiz):
```bash
cd engelsizrota/yolo-server
./baslat-raspberrypi.sh                                          # tarayıcıdan gelen kareler
./baslat-raspberrypi.sh --source "http://deneyap.local:81/stream"   # Deneyap kamerası (hub)
```
Sayfada **Aktif ML / AI Motoru → “YOLO sunucusu · Raspberry Pi”** seçin; adres kendiliğinden
`ws://raspberrypi.local:8000/ws` olur (Pi'nin adı farklıysa değiştirin) → **Sunucuya Bağlan**. Bağlanınca model kutusunda
**YOLOE · Pi** ve durum satırında Pi'nin modeli görünür. Aynı ağdaki cihazlar `http://<pi-adı>.local:8000` adresinden de açabilir. Pi'de hız kartın işlemcisine bağlıdır;
saniyedeki tespit sayısı sayfanın üst köşesinde görünür.

## 4. Bilinen sınırlar
Açık sözcüklü model hiç görmediği engelleri bulur ama Türkiye kaldırımlarına özel eğitilmiş bir model kadar isabetli değildir:
bazı nesneleri benzer bir adla etiketleyebilir (ör. bariyer → bank) ve çukurun dış hattını geniş çizebilir.
En yüksek doğruluk için YOLOE/YOLO modeli kendi fotoğraflarınızla ince ayar (fine-tune) yapılıp `--model` ile verilebilir.
