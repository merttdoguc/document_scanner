# Belge Tarayıcı (Python + OpenCV)

Python ve OpenCV kullanılarak geliştirilmiş, fotoğraflardaki belgeleri otomatik olarak tespit eden, perspektifini kuş bakışı düzleştiren ve gölgeleri temizleyerek taranmış siyah-beyaz / renkli çıktı üreten modüler bir komut satırı uygulamasıdır.

## Öne Çıkan Özellikler

- **Çok Stratejili Belge Tespiti & Kalite Puanlama:** Tek bir yönteme bağlı kalmak yerine 3 farklı strateji (Kenar Tespiti, HSV Doygunluk Maskesi ve Adaptif Eşikleme Yedeği) ile aday dörtgenler üretir ve geometrik kalite puanına göre en doğru belgeyi otomatik seçer.
- **Kuş Bakışı Perspektif Düzeltme:** Tespit edilen 4 köşeyi `[Sol-Üst, Sağ-Üst, Sağ-Alt, Sol-Alt]` sırasına dizip orijinal çözünürlükte `warpPerspective` ile düzleştirir.
- **Gölgeye Dayanıklı Netleştirme:** `adaptiveThreshold` (`ADAPTIVE_THRESH_GAUSSIAN_C`) kullanarak eğimli ışık ve gölgeler altında bile okunaklı, taranmış siyah-beyaz çıktı üretir.
- **Windows Türkçe Karakter Desteği:** `cv2.imread` / `cv2.imwrite` yerine `np.fromfile` + `cv2.imdecode` ve `cv2.imencode` + `.tofile()` kullanarak `Masaüstü` gibi Türkçe karakter içeren yollarda sorunsuz çalışır.
- **Tek Dosya ve Toplu Klasör Tarama:** Komut satırından tek bir fotoğrafı veya bir klasördeki tüm görselleri tek seferde işleyebilir.
- **Debug Modu:** `--debug` bayrağıyla gri tonlama, kenar/maske haritası ve tespit edilen 4 köşe çizimlerini `output/debug/` altına kaydeder (belge bulunamadığında bile teşhis için gri ve kenar görsellerini kaydeder).

---

## Proje Yapısı

```text
document_scanner/
├── scanner.py         # Çekirdek görüntü işleme hattı, 3 strateji, kalite puanlama ve Unicode-güvenli I/O
├── main.py            # argparse tabanlı komut satırı (CLI) giriş noktası
├── requirements.txt   # Bağımlılıklar (opencv-python, numpy)
├── samples/           # Örnek girdi fotoğrafları
├── output/            # Taranmış çıktılar ve --debug ara görselleri
└── tests/             # Sentetik belge üretici, birim testleri ve CLI testleri (27 test)
```

---

## Sistem Nasıl Çalışır?

```mermaid
flowchart TD
    A["1. Görüntü Okuma<br/>(Unicode-güvenli np.fromfile + imdecode)"] --> B["2. Ölçekleme<br/>(target_height=500, cv2.INTER_AREA, ratio saklama)"]
    B --> C["3. Çok Stratejili Aday Üretimi"]
    C --> S1["Strateji 1: Standart Kenar<br/>Gray + Blur/Bilateral + Canny + MORPH_CLOSE<br/>(+ düşük kontrast için CLAHE çok eşikli Canny)"]
    C --> S2["Strateji 2: Renk/Doygunluk Maskesi<br/>HSV S-kanalı + Otsu + copyMakeBorder + convexHull"]
    S1 --> P["4. Ortak Kalite Puanlama<br/>(Alan %20-%95, Dışbükeylik, 60°-120° Açı, Kenar Teması)"]
    S2 --> P
    P -- "Geçerli aday yoksa" --> S3["Strateji 3: Yedek<br/>Bilateral + Adaptive Threshold + minAreaRect"]
    S3 --> P
    P --> D["5. En Yüksek Puanlı 4 Köşe Seçimi<br/>[TL, TR, BR, BL] -> orijinal çözünürlüğe taşıma"]
    D --> E["6. Perspektif Düzeltme<br/>(getPerspectiveTransform + warpPerspective)"]
    E --> F["7. Çıktı Üretimi<br/>color (BGR) / bw (Adaptive Threshold) / both"]
```

### 1. Ön İşleme ve Ölçekleme
- Görüntü, yüksekliği `target_height` (varsayılan `500 px`) değerinden büyükse en-boy oranı korunarak `cv2.INTER_AREA` ile küçültülür ve `ratio = orijinal_yükseklik / yeni_yükseklik` saklanır. Zaten `<= 500 px` ise büyütme yapılmaz (`ratio = 1.0`).
- Tüm köşe tespiti hız ve gürültü azaltma için bu ölçeklenmiş görüntüde yapılır; ardından bulunan 4 köşe `ratio` ile çarpılarak **orijinal yüksek çözünürlüklü görüntüden** kesilir.

### 2. Üçlü Aday Üretim Stratejisi
- **Strateji 1 — Standart Kenar (`canny_edge`):** `BGR -> GRAY`, `GaussianBlur` (veya `--bilateral` ile `bilateralFilter`), `Canny` kenar tespiti ve kopuk kenarları birleştiren `MORPH_CLOSE` uygular. Koyu veya düz zeminlerde en keskin köşeleri verir. Düşük kontrastlı (ör. beyaz masa üzerinde beyaz fiş) fotoğraflar için CLAHE yerel kontrast güçlendirmeli çok eşikli Canny adayları da üretir.
- **Strateji 2 — Renk/Doygunluk Maskesi (`hsv_saturation`):** Görüntüyü HSV uzayına çevirip doygunluk (`S`) kanalında Otsu eşiklemesi uygular. Ahşap/renkli masalarda masa desenini ve kağıt içindeki tabloları yok sayarak kağıdı tek parça yakalar. `copyMakeBorder` + `convexHull` sayesinde alt veya yan kenarı fotoğraf sınırına dayanan belgeleri de düzgün kapatır.
- **Strateji 3 — Yedek (`adaptive_fallback`):** İlk iki strateji geçerli bir dörtgen bulamazsa son çare olarak `bilateralFilter` + `adaptiveThreshold` ve yüksek dikdörtgensellik korumalı `minAreaRect` ile aday üretir.

### 3. Kalite Puanlama (Otomatik Seçim)
Her adayın 4 köşesi ortak bir kalite fonksiyonuyla puanlanır ve en yüksek puanlı aday seçilir:
- **Dışbükeylik (`cv2.isContourConvex`):** İçe bükük (kum saati benzeri) bozuk dörtgenler kesin olarak elenir.
- **Alan Oranı:** Toplam görüntü alanının `%20–%95` aralığındaki belgeler yüksek puan alır (böylece belge içindeki küçük başlık tabloları veya kutucuklar otomatik olarak elenir).
- **Köşe İç Açıları:** 4 iç açısı `60°–120°` aralığında olan perspektifli dikdörtgenler yüksek puan alır; `<48°` veya `>132°` sivri/bozuk şekiller reddedilir.
- **Kenar Teması Dengesi:** Bir kenarı fotoğraf çerçevesine dayanan (altı kesik) belgeler tolere edilirken, `>= 3` kenarı dış çerçeveye yapışan yanlış taşmalar elenir.

### 4. Perspektif Düzeltme ve Siyah-Beyaz Netleştirme
- Seçilen 4 köşe `x+y` (Sol-Üst, Sağ-Alt) ve `y-x` (Sağ-Üst, Sol-Alt) toplam/farklarıyla `[TL, TR, BR, BL]` sırasına dizilir.
- Karşılıklı kenarların Öklid uzunluklarından hedef genişlik (`maxWidth`) ve yükseklik (`maxHeight`) hesaplanarak `cv2.getPerspectiveTransform` ve `cv2.warpPerspective` ile belge düzleştirilir.
- Siyah-beyaz (`bw`) modda `cv2.adaptiveThreshold(..., cv2.ADAPTIVE_THRESH_GAUSSIAN_C, ...)` ile gölgeler temizlenir ve yazılar netleştirilir.

---

## Kurulum

Python 3.10+ önerilir. Gerekli paketleri kurun:

```bash
pip install -r requirements.txt
```

> **Windows Notu:** PowerShell'de `python` komutu Windows Store kısayoluna düşüyorsa tüm komutlarda `python` yerine `py` başlatıcısını kullanabilirsiniz (`py -m pip install -r requirements.txt`).

---

## Kullanım

### Tek Bir Fotoğrafı Tarama
```bash
py main.py --input samples/real_yirtik_kilavuz.png --output output --mode both --debug
```

### Bir Klasördeki Tüm Fotoğrafları Toplu Tarama
```bash
py main.py --input samples --output output --mode both
```

### Sadece Siyah-Beyaz Çıktı ve Bilateral Filtre ile Tarama
```bash
py main.py -i samples/real_burusuk_fis.png -o output -m bw --bilateral
```

### CLI Parametreleri

| Parametre | Kısa | Varsayılan | Açıklama |
|---|---|---|---|
| `--input` | `-i` | *(zorunlu)* | Tek bir görsel dosyasının veya görselleri içeren klasörün yolu |
| `--output` | `-o` | `output` | Çıktıların kaydedileceği klasör |
| `--mode` | `-m` | `both` | Çıktı modu: `color` (renkli), `bw` (siyah-beyaz) veya `both` (ikisi de) |
| `--bilateral` | — | `False` | Ön işlemede `GaussianBlur` yerine kenar koruyucu `bilateralFilter` kullanır |
| `--debug` | — | `False` | Ara görüntüleri `<output>/debug/` altına kaydeder |
| `--target-height` | — | `500` | Kontur tespiti için ölçekleme hedef yüksekliği (piksel) |

Desteklenen girdi uzantıları: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif`, `.tiff`, `.webp`.

### Çıktı Dosyası İsimlendirme
Girdi dosyası `belge.jpg` ise:
- Renkli çıktı: `output/belge_scanned_color.png`
- Siyah-beyaz çıktı: `output/belge_scanned_bw.png`
- Debug çıktıları (`--debug` verildiğinde):
  - `output/debug/belge_01_gray.png`
  - `output/debug/belge_02_edges.png`
  - `output/debug/belge_03_corners.png`

---

## Örnek Sonuçlar

Repo içindeki gerçek kamera çekimlerinden elde edilen örnek çıktılar:

| Orijinal Fotoğraf | Düzleştirilmiş Renkli | Taranmış Siyah-Beyaz |
|---|---|---|
| ![Yırtık kılavuz](samples/real_yirtik_kilavuz.png) | ![Yırtık kılavuz renkli](output/real_yirtik_kilavuz_scanned_color.png) | ![Yırtık kılavuz S/B](output/real_yirtik_kilavuz_scanned_bw.png) |
| ![Ahşap masa dergi](samples/real_ahsap_dergi.png) | ![Ahşap masa dergi renkli](output/real_ahsap_dergi_scanned_color.png) | ![Ahşap masa dergi S/B](output/real_ahsap_dergi_scanned_bw.png) |
| ![Buruşuk fiş](samples/real_burusuk_fis.png) | ![Buruşuk fiş renkli](output/real_burusuk_fis_scanned_color.png) | ![Buruşuk fiş S/B](output/real_burusuk_fis_scanned_bw.png) |

---

## Testler ve Tip Kontrolü

Otomatik test paketini (sentetik perspektifli, gölgeli, düşük kontrastlı, ahşap zeminli/altı kesik belgeler, negatif testler, Türkçe yol ve CLI testleri) çalıştırmak için:

```bash
py -m unittest discover -s tests -v
```

Statik tip kontrolü için (`mypy` kuruluysa):

```bash
py -m mypy scanner.py main.py tests
```
