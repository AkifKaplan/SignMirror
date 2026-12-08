# SignMirror

**Gerçek zamanlı işaret dili öğrenme ve görüntü işleme tabanlı doğruluk analizi**  
*(Real-Time Sign Language Learning and Accuracy Analysis Using Image Processing)*

SignMirror, Türk İşaret Dili (TİD) öğrenmek isteyen bireylerin web kamerası karşısında gerçekleştirdikleri el hareketlerini referans görüntülerle karşılaştıran, referans eli kullanıcı görüntüsünün üzerine yarı saydam (maskeli Alpha Blending) olarak bindiren ve parmak bazlı düzeltme önerileri sunan bir eğitim prototipidir.

> **Not:** Sistem bir çeviri aracı veya dilbilimsel doğruluk garantisi değil, görsel pratik ve geometrik uyum analizi yardımcısıdır.

---

## Mimari ve Özellikler

- **Ön İşleme (`modules/preprocessing.py`):** Gaussian Blur (`5×5`), Grayscale, HSV, YCrCb, RGB dönüşümleri ve isteğe bağlı CLAHE aydınlatma dengeleme.
- **El Takibi (`modules/hand_tracking.py`):** MediaPipe Hand Landmarker (21 eklem noktası, çift el desteği ve güvenilirlik denetimi).
- **Segmentasyon ve Morfoloji (`modules/segmentation.py`):** Landmark destekli adaptif renk (Hibrit), GrabCut, MOG2 Arka Plan Çıkarma ve `MORPH_OPEN` / `MORPH_CLOSE` maske temizleme.
- **Kontur ve Şekil Analizi (`modules/contour_analysis.py`):** Canny kenar tespiti, dış kontur, Convex Hull, Convexity Defects ve Hu Moments.
- **Geometrik Hizalama (`modules/image_registration.py`):** Kararlı avuç içi ve bilek noktaları üzerinden `cv2.estimateAffinePartial2D` ile ölçek, öteleme ve dönme hizalaması (`INTER_NEAREST` maske dönüşümü).
- **Maskeli Alpha Blending (`modules/overlay.py`):** Yalnızca hizalanmış referans el maskesi içinde yarı saydam harmanlama ($\alpha = 0.35$, kullanıcı tarafından ayarlanabilir) ve kırmızı eklem hata işaretleme.
- **Çoklu Metrik Uyum Puanı (`modules/angle_analysis.py`, `modules/similarity.py`):**
  $$\text{Score} = 0.35L + 0.30A + 0.25I + 0.10H$$
  - $L$: Avuç uzunluğuna normalize Öklid landmark mesafesi
  - $A$: Eklem açıları ve el yönü (palm facing dahil)
  - $I$: Hizalanmış silüet maskeleri arası IoU
  - $H$: Hu Moments kontur şekil eşleşmesi
- **Türkçe Parmak Bazlı Geri Bildirim ve Eklem Uyarı Kutusu (`modules/feedback.py`, `ui/main_window.py`):** Hatalı eklemi (ör. *İşaret Orta Eklemi PIP #6*, hedef/mevcut açı farkı ve düzeltme yönüyle birlikte) canlı **WarningBox** panelinde ve isteğe bağlı pop-up `QMessageBox.warning` penceresinde bildirir.
- **Hareketli İşaret Analizi (`modules/motion_analysis.py`):** Optical Flow (Farneback & Lucas–Kanade) ve hız farklarına dayanıklı Dynamic Time Warping (DTW).
- **Masaüstü Arayüz ve Kelime Pratiği (`ui/main_window.py`):** Sadeleştirilmiş, sabit yükseklikli (kayma yapmayan) PyQt6 arayüzü; `A–Z` + `I Love You` (27 yüksek çözünürlüklü stüdyo el fotoğrafı + 21 ince eklem haritası), `G/Ğ/K/P/Q` el-dışı & yan-profil uyumu, `%70+` uyumda otomatik harf geçişi, son harfte kamera önizlemesi üstünde kelime tamamlama bildirimi (5 sn sonra otomatik temizleme), kameradan referans kaydetme ve SQLite gelişim geçmişi.

---

## Kurulum ve Çalıştırma

Sanal ortam hazır olarak `.venv/` altında kuruludur. Uygulamayı başlatmak için:

```powershell
cd C:\Users\akifk\.gemini\antigravity\scratch\SignMirror
.\.venv\Scripts\python.exe main.py
```

Diğer çalışma modları:

```powershell
# Fiziksel kamera olmadan sentetik demo simülasyonuyla başlatma
.\.venv\Scripts\python.exe main.py --demo

# İkincil kamera ile başlatma
.\.venv\Scripts\python.exe main.py --camera 1

# Bölüm 10 ablasyon deneyini çalıştırma ve results/ altına grafik üretme
.\.venv\Scripts\python.exe main.py --evaluate

# Birim ve entegrasyon testlerini çalıştırma
.\.venv\Scripts\pytest.exe -v
```

---

## Docker ile Çalıştırma

Proje [Dockerfile](Dockerfile) ve [docker-compose.yml](docker-compose.yml) ile tamamen konteynerize edilmiştir.

```powershell
# İmajı oluşturma
docker build -t signmirror:latest .

# Konteyner içinde birim ve entegrasyon testlerini çalıştırma
docker run --rm -e QT_QPA_PLATFORM=offscreen --entrypoint pytest signmirror:latest -v

# Bölüm 10 ablasyon deneyini konteynerde çalıştırıp sonuçları yerel results/ klasörüne yazma
docker run --rm -e QT_QPA_PLATFORM=offscreen -v "${PWD}/dataset:/app/dataset" -v "${PWD}/results:/app/results" signmirror:latest --evaluate
```

**Docker Compose ile:**

```bash
# Test ve değerlendirme araçları
docker compose --profile tools run --rm test
docker compose --profile tools run --rm evaluate

# Linux X11 masaüstü GUI (kamera ile):
xhost +local:docker
docker run --rm -e DISPLAY=$DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix --device /dev/video0:/dev/video0 -v "$(pwd)/dataset:/app/dataset" -v "$(pwd)/results:/app/results" signmirror:latest
```

> **Windows Notu:** Docker Desktop Windows üzerinde doğrudan USB web kamerası paylaşımını sınırladığı için, fiziksel web kamerasıyla canlı pratik için yerel Python ortamı (`python main.py`), değerlendirme/test ve taşınabilir dağıtım için Docker imajı önerilir.

---

## Proje Dizin Yapısı

```text
SignMirror/
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── main.py
├── requirements.txt
├── models/
│   └── hand_landmarker.task
├── modules/
│   ├── camera.py
│   ├── preprocessing.py
│   ├── segmentation.py
│   ├── hand_tracking.py
│   ├── contour_analysis.py
│   ├── image_registration.py
│   ├── overlay.py
│   ├── angle_analysis.py
│   ├── similarity.py
│   ├── motion_analysis.py
│   ├── feedback.py
│   ├── reference_manager.py
│   ├── pipeline.py
│   ├── database.py
│   └── evaluation.py
├── ui/
│   └── main_window.py
├── dataset/
│   ├── references/
│   ├── correct/
│   ├── incorrect/
│   ├── videos/
│   └── annotations.csv
├── tests/
│   └── test_signmirror.py
└── results/
```
