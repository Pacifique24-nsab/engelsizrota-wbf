# EngelsizRota · Akıllı Engel & Rota Asistanı

> **Bu depo deneysel ikiz sürümdür (WBF füzyon denemeleri).**
> Asıl, sunumda kullanılan sürüm: https://github.com/Pacifique24-nsab/engelsizrota —
> burada yapılan değişiklikler asıl sürümü etkilemez.
> İkiz canlı bağlantı (Pages açılınca): https://pacifique24-nsab.github.io/engelsizrota-wbf/

Engelli bireyler için yapay zekâ destekli erişilebilir yaya rotası ve engel uyarı asistanı.
Kırıkkale Üniversitesi · Gazi AI Tech 2026 Final · Akıllı Şehirler

**Canlı uygulama:** https://pacifique24-nsab.github.io/engelsizrota/

<img src="qr/engelsizrota-qr.png" width="220" alt="EngelsizRota QR kodu">

QR kodu: [SVG (baskı)](qr/engelsizrota-qr.svg) · [PNG](qr/engelsizrota-qr.png) · [A6 kart](qr/engelsizrota-qr-kart-A6.png) · [Sunum slaytı](qr/engelsizrota-qr-slayt.png).
Uygulamadaki **📱 QR** düğmesi kodu tam ekran gösterir.

## Nasıl kullanılır / How to use
1. Bağlantıyı Chrome'da açın (telefon, iPad, dizüstü, MacBook — hepsi çalışır).
2. **Kamera kaynağı:** “Bu cihazın kamerası” → kullanmak istediğiniz kamerayı seçin.
3. **Aktif ML / AI Motoru** — üç seçenek:
   - **Bu cihazda · YOLOE (33 engel türü + dış hat)** — varsayılan. Merdiven, bordür, çukur/bozuk zemin, koni, bariyer,
     direk, araç, insan… Sunucu gerekmez; model bir kez iner (telefon/tablet: nano ≈11 MB, bilgisayar: small ≈41 MB).
   - **Bu cihazda · COCO-SSD** — en hafif yedek (80 günlük nesne), eski telefonlar için.
   - **YOLO sunucusu · bu bilgisayar / dizüstü** — aynı YOLOE modeli bir bilgisayarın GPU'sunda (`yolo-server/`); canlı demo için en hızlısı.
   - **YOLO sunucusu · Füzyon (YOLOE + YOLOv8 · WBF) · deneysel** — yalnızca bu ikiz sürümde. Aynı sunucu, aynı kareyi
     hem YOLOE'ye hem YOLOv8'e verir ve kutuları Weighted Boxes Fusion ile birleştirir (aşağıya bakın).
   - **YOLO sunucusu · Raspberry Pi** — sunucu Pi'de (`baslat-raspberrypi.sh`), adres `raspberrypi.local`.
4. **▶ Kamerayı başlat** → kamera ve konum iznine **İzin ver**.

Tarayıcı içi modeller cihazın GPU'sunu (WebGPU/WebGL) kullanır, yoksa işlemciye geçer.
WebGPU sorun çıkarırsa adresin sonuna `?ep=wasm` ekleyerek işlemciye zorlayabilirsiniz.

## Özellikler / Features
- Canlı kamera + HUD kutuları ve dış hatlar (YOLOE-26 · ONNX Runtime Web; COCO-SSD · TensorFlow.js)
- Çok duyulu uyarı merkezi (Türkçe sesli uyarı, bip, titreşim)
- Haritada engel işaretleme ve engelden kaçınan rota (OSRM + Leaflet)
- Lenovo Legion Glasses için Gözlük HUD modu
- GeoJSON engel raporu

## Füzyon (deneysel): YOLOE + YOLOv8 · Weighted Boxes Fusion
Sunucu ilk açılışta GPU varsa `yolov8s.pt`'yi (~22 MB, bir kez internet) arka planda hazırlar. Sayfada **Füzyon** seçilince:
- **İki modelin de tanıdığı türler** (insan, araç, bisiklet, köpek, bank, trafik ışığı…): aynı nesnenin kutuları güvene göre
  ağırlıklı ortalanır (WBF, IoU 0.55). Kutuda **“2 model”** yazar. Yalnızca bir modelin gördüğü kutu kaybolmaz, güveni düşmez.
- **Yalnızca YOLOE'nin tanıdıkları** (merdiven, bordür, çukur, koni, bariyer…) olduğu gibi geçer.
- **Yalnızca YOLOv8'in tanıdıkları** (çanta, valiz, saksı, şemsiye, kedi…) listeye eklenir (`v8` etiketi).

Füzyon seçili değilken sunucu asıl sürümle birebir aynı sonucu verir. Bağlantı kopmadan YOLOE ↔ Füzyon arasında geçilebilir.
Asıl sürümün sunucusuna bağlanırsanız sayfa “bu sunucu füzyonu desteklemiyor” der ve YOLOE ile devam eder.

## YOLO sunucusu: 33 engel türü + dış hat (isteğe bağlı)
Daha güçlü tespit için `yolo-server/` klasöründeki sunucuyu herhangi bir bilgisayarda çalıştırın
(NVIDIA GPU, Apple GPU veya CPU). Varsayılan model **YOLOE-26**: eğitim gerektirmeden merdiven, bordür, çukur/bozuk zemin,
koni, bariyer, direk, araç, insan… dahil 33 engel türünü tanır ve dış hatlarını çizer.
Windows'ta `baslat-windows.bat`, Mac'te `baslat-mac.command`, Raspberry Pi'de `baslat-raspberrypi.sh`. Ayrıntılar: [yolo-server/README.md](yolo-server/README.md).

## Yerel donanım modu / Local hardware mode
Deneyap Kart kamerası, mesafe sensörü ve YOLO sunucusu yerel ağda `http://` ile çalışır.
Tarayıcılar `https://` sayfadan `http://` cihazlara erişimi engellediği için bu modlar
uygulama yerel sunucudan (ör. `http://localhost:8000` veya sunucu bilgisayarın / Raspberry Pi'nin adresi) açıldığında kullanılır.

## Ekip
Arda Mira Demirci · Elif Kaplan · Kübra Aydın · Meriç Aydoğdu
Danışmanlar: Doç. Dr. Hacı Mehmet Alakaş · Dr. Öğr. Üyesi Mustafa Yurdakul
