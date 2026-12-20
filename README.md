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

- **Öğretici (`modules/tutorial.py`, `ui/tutorial_panel.py`):** Sağ paneldeki *Öğretici* sekmesinde iki yönlü alıştırma:
  - *Kelime → İşaret:* Program zorluk seviyesine göre (Kolay/Orta/Zor) rastgele bir kelime verir, kullanıcı kamerada harf harf işaretler. Referans el ve bindirme gizlidir; **İpucu** önce harfin tarifini, ikinci basışta referans eli açar.
  - *İşaret → Kelime:* Program kelimeyi el işareti görselleriyle gösterir (tıklayınca büyür), kullanıcı yazılı halini girer. **İpucu** sıradaki harfi açar; yanlış cevapta doğru/yanlış harfler renklendirilir. Ç/C, Ğ/G, İ/I, Ö/O, Ş/S, Ü/U aynı işaret olduğundan eşdeğer kabul edilir.
  - Puan, seri ve kullanılan ipucu sayısı takip edilir (ipucu ve yanlış deneme puan düşürür).

- **Benzer Harf Ayırıcı (`modules/letter_discriminator.py`):** Kullanıcının eli tüm harf şablonlarıyla (aynalı ve el-tersi varyantlarıyla) karşılaştırılır. El başka bir harfe belirgin biçimde daha çok benziyorsa (ör. S hedefinde N) puan %60 ile sınırlanır ve hangi harfe benzediği söylenir. *Analiz → Benzer harf kontrolü* ile kapatılabilir.
- **El Tersi K ve Kişisel Kalibrasyon (`modules/user_templates.py`):** K için gerçek V elinden türetilmiş el-tersi şablonları (başparmak işaret ve orta parmak arasında) eklenmiştir. Bir harf doğru yapıldığı halde tanınmıyorsa Öğretici'deki *Bu harfi kendi elimle kaydet* düğmesi pozu `dataset/user_templates.json` dosyasına kaydeder (harf başına en fazla 5). Kayıtlı pozlar puanlamada ve harf ayırıcıda ek referans olarak kullanılır.

- **Çoğaltılmış Şablon Bankası (`modules/pose_bank.py`):** K, G, P, Q gibi el tersi veya yan profil harflerinde MediaPipe'ın iskelet tahmini görüş açısına göre çok değişir (aynı K fotoğrafı yatay çevrilince U/V'ye yakın bir iskelet çıkar). Bu yüzden her referans fotoğrafı aynalanır, döndürülür ve ölçeklenir; her kopyadan MediaPipe'ın çıkardığı 2B ve 3B iskelet o harfin şablonu olur (27 harf × 8 kopya). Karşılaştırma elin kendi koordinat sisteminde (avuç içi/el tersi ve sağ/sol elden bağımsız) 3B + 2B karma uzaklıkla yapılır; elin görüntüdeki yönü ayrı bir terimdir (H/U, P/K, Q/G ayrımı). Harf kabulüne banka karar verir; banka poz puanı 2B skordan yüksekse o kullanılır. Banka ilk açılışta üretilir ve `dataset/references/*/pose_bank.json` içine önbelleğe alınır.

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

## Hareket demosu · Farklı hızlarda işaret

Hız farkını göstermek için hareketli bir el işaretini önce normal, sonra
yavaş tempoda yapın. İki kayıtta aynı eli, kamera açısını ve ayna ayarını
kullanın. Eliniz kadrajdayken klibi işaretin başlangıcında başlatın ve
hareket bitince durdurun. Klip başına en fazla 10 saniye kullanın.

Uygulamada **Hareket Demosu** sekmesini açın. Sağdaki listeden işareti
seçip referans görseline ve ipucuna bakın. **Normal kaydı başlat** ve
**Yavaş kaydı başlat** ile ayrı ayrı çekin veya her satırdaki **Video seç**
düğmesiyle farklı tempoda çekilmiş iki video yükleyin.
Hareketten sonra elinizi son pozda yaklaşık 1,5 saniye sabit tutun.
Uygulama kaydı otomatik bitirir. İsterseniz **Kaydı bitir** düğmesini de
kullanabilirsiniz. **Eşleştir ve oynat** sonucu sekmede açar.
Zaman çubuğundan eşleşen karelere gidin veya **MP4 kaydet** ile sunum için
dışa aktarın. Kamera kayıtları oturum boyunca geçici olarak saklanır.

Aynı işlem proje klasöründen komut satırıyla da yapılabilir:

```powershell
python main.py --motion-demo normal.mp4 yavas.mp4 results/hareket_demosu.mp4
```

Çıktıyı sunumda doğrudan oynatabilirsiniz. Turkuaz iskelet normal kaydın,
turuncu iskelet yavaş kaydın elidir.
İkisi de yavaş kaydın görüntüsü üzerinde gösterilir. Üstte
eşleşen kare numaraları yazılır.
Farklı numaralı bir eşleşmede duraklayarak DTW'nin hangi iki kareyi aynı
hareket evresine yerleştirdiğini gösterebilirsiniz.

En fazla 15 kare/sn örneklenir. DTW, başlangıç bileğine ve ilk avuç
uzunluğuna göre normalize edilen bilek ve beş parmak ucu ile 15 eklem
açısını kullanır. Eşleşen her karede normal iskelet, yavaş kayıttaki
bileğe ötelenir ve o karenin avuç uzunluğuna göre ölçeklenir. Yavaş kayıtta el
güvenilir biçimde algılanamazsa ilgili karede bindirme gizlenir.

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
