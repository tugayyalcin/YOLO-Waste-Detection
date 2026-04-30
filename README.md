# YAM435 Cam Tespiti Projesi

Bu proje, YOLO (You Only Look Once) modelleri kullanarak cam nesnelerinin tespiti için geliştirilmiştir. Farklı YOLO sürümleri (YOLOv5, YOLOv8, YOLOv10, YOLOv11) ile eğitim, test ve model karşılaştırması yapılmaktadır. Ayrıca modellerin ONNX ve TFLite formatlarına dönüştürülmesi de desteklenmektedir.

## 📋 Proje İçeriği

- **Veri Seti**: Metal,Cam,Plastik,Kağıt ve Organik nesnelerinin bulunduğu görüntü ve etiket verileri (train, valid, test klasörlerinde)
- **Modeller**: Önceden eğitilmiş YOLO modelleri ve eğitim sonrası oluşturulan modeller
- **Kod Dosyaları**: Eğitim, test, analiz ve dönüştürme işlemleri için Python scriptleri
- **Sonuçlar**: Eğitim ve test sonuçları runs/detect/ klasöründe

## 🛠️ Kurulum ve Gereksinimler

### Sistem Gereksinimleri
- Python 3.8+
- CUDA uyumlu GPU (önerilir, CPU ile de çalışır)
- Minimum 8GB RAM

### Bağımlılıklar

Proje bağımlılıklarını requirements.txt dosyasından otomatik olarak kurabilirsiniz:

```bash
pip install -r requirements.txt
```

Veya manuel olarak temel paketleri kurmak için:

```bash
pip install ultralytics torch torchvision torchaudio
pip install onnx onnx2tf tensorflow
pip install pandas matplotlib seaborn
```

### GPU Kurulumu
CUDA ve PyTorch GPU versiyonunu kurmak için:
```bash
# PyTorch GPU kurulumu (CUDA 11.8 için)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

## 📁 Dosya Açıklamaları

### Ana Kod Dosyaları

#### `gpu_kontrol.py`
**Açıklama**: Sistem ve GPU durumunu kontrol eder. Eğitim öncesi donanım kontrolü için kullanılır.

**Çalıştırma**:
```bash
python gpu_kontrol.py
```
**Çıktı**: Sistem bilgisi, GPU algılama durumu ve VRAM miktarı.

#### `convert_onnx_to_tflite.py`
**Açıklama**: Eğitilmiş modelin ONNX formatından TFLite formatına dönüştürülmesini sağlar. Mobil cihazlarda kullanım için optimize eder.

**Çalıştırma**:
```bash
python convert_onnx_to_tflite.py
```
**Gereksinimler**: `onnx2tf` aracının kurulu olması ve ONNX dosyasının mevcut olması.

#### `export_onnx_only.py`
**Açıklama**: Eğitilmiş YOLO modelini ONNX formatına dışa aktarır. Diğer formatlara dönüştürme öncesi kullanılır.

**Çalıştırma**:
```bash
python export_onnx_only.py
```
**Çıktı**: ONNX formatında model dosyası.

#### `manual_tflite_convert.py`
**Açıklama**: Manuel TFLite dönüştürme işlemi. Özel parametrelerle TFLite optimizasyonu yapar.

**Çalıştırma**:
```bash
python manual_tflite_convert.py
```

#### `reexport_no_nms.py`
**Açıklama**: Non-Maximum Suppression (NMS) olmadan modeli yeniden dışa aktarır. Özel kullanım senaryoları için.

**Çalıştırma**:
```bash
python reexport_no_nms.py
```

#### `tum_modeller_karsilastirma.py`
**Açıklama**: Eğitilmiş tüm modellerin performansını karşılaştırır. mAP, precision, recall gibi metrikleri hesaplar ve görselleştirir.

**Çalıştırma**:
```bash
python tum_modeller_karsilastirma.py
```
**Çıktı**: Karşılaştırma tablosu ve grafikler.

### Model Eğitim Dosyaları

#### YOLOv10 Dosyaları

##### `models/yolov10/yolo10n_egitim_nano.py`
**Açıklama**: YOLOv10 nano modelini cam veri seti üzerinde eğitir. NMS-Free (Non-Maximum Suppression gerektirmeyen) model kullanır.

**Çalıştırma**:
```bash
python models/yolov10/yolo10n_egitim_nano.py
```
**Parametreler**: 50 epoch, 512px resim boyutu, batch=8, GPU kullanımı.

##### `models/yolov10/yolo10n_model_analizi.py`
**Açıklama**: Eğitilmiş YOLOv10 modelinin detaylı analizini yapar. mAP, precision, recall metriklerini hesaplar ve confusion matrix oluşturur.

**Çalıştırma**:
```bash
python models/yolov10/yolo10n_model_analizi.py
```
**Çıktı**: Performans metrikleri ve görseller.

##### `models/yolov10/yolo10n_test_sonuc.py`
**Açıklama**: YOLOv10 modelinin test sonuçlarını görselleştirir. Rastgele seçilen test görüntülerinde tahmin yapar.

**Çalıştırma**:
```bash
python models/yolov10/yolo10n_test_sonuc.py
```
**Çıktı**: Tahmin sonuçları ile işaretlenmiş görüntüler.

#### YOLOv5 Dosyaları

##### `models/yolov5/yolo5n_egitim_yolov5.py`
**Açıklama**: YOLOv5 nano modelini cam veri seti üzerinde eğitir. Klasik YOLOv5 mimarisini kullanır.

**Çalıştırma**:
```bash
python models/yolov5/yolo5n_egitim_yolov5.py
```
**Parametreler**: 50 epoch, 512px resim boyutu, batch=8.

##### `models/yolov5/yolo5_model_analizi.py`
**Açıklama**: YOLOv5 modelinin performans analizini yapar.

**Çalıştırma**:
```bash
python models/yolov5/yolo5_model_analizi.py
```

##### `models/yolov5/yolo5nu_test_sonuc.py`
**Açıklama**: YOLOv5 modelinin test sonuçlarını gösterir.

**Çalıştırma**:
```bash
python models/yolov5/yolo5nu_test_sonuc.py
```

#### YOLOv8 Dosyaları

##### `models/yolov8/yolo8n_egitim_nano.py`
**Açıklama**: YOLOv8 nano modelini eğitir. RTX 3050 için optimize edilmiş parametrelerle çalışır.

**Çalıştırma**:
```bash
python models/yolov8/yolo8n_egitim_nano.py
```
**Parametreler**: 50 epoch, 512px, batch=8, GPU kullanımı.

##### `models/yolov8/yolo8n_model_analizi_nano.py`
**Açıklama**: YOLOv8 model analizini yapar ve metrikleri hesaplar.

**Çalıştırma**:
```bash
python models/yolov8/yolo8n_model_analizi_nano.py
```

##### `models/yolov8/yolo8n_test_sonuc_nano.py`
**Açıklama**: YOLOv8 test sonuçlarını görselleştirir.

**Çalıştırma**:
```bash
python models/yolov8/yolo8n_test_sonuc_nano.py
```

#### YOLOv11 Dosyaları

##### YOLOv11 Medium (m) Dosyaları

###### `models/yolov11/yolov11m/yolo11m_egitim_medium.py`
**Açıklama**: YOLOv11 medium modelini cam veri seti üzerinde eğitir. Daha yüksek doğruluk için orta boy model kullanır.

**Çalıştırma**:
```bash
python models/yolov11/yolov11m/yolo11m_egitim_medium.py
```
**Parametreler**: 50 epoch, 512px, batch=8, GPU kullanımı, AMP (Automatic Mixed Precision).

###### `models/yolov11/yolov11m/yolo11m_model_analizi.py`
**Açıklama**: YOLOv11m modelinin detaylı performans analizini yapar.

**Çalıştırma**:
```bash
python models/yolov11/yolov11m/yolo11m_model_analizi.py
```
**Çıktı**: mAP50, mAP50-95, precision, recall değerleri.

###### `models/yolov11/yolov11m/yolo11m_test_sonucu.py`
**Açıklama**: YOLOv11m modelinin test sonuçlarını görselleştirir. Rastgele test görüntülerinde tahmin yapar.

**Çalıştırma**:
```bash
python models/yolov11/yolov11m/yolo11m_test_sonucu.py
```

###### `models/yolov11/yolov11m/yolo11m_train_100_epoch.py`
**Açıklama**: YOLOv11m modelini 100 epoch ile eğitir. Daha uzun eğitim için.

**Çalıştırma**:
```bash
python models/yolov11/yolov11m/yolo11m_train_100_epoch.py
```

###### `models/yolov11/yolov11m/yolo11m_test_sonuc100.py`
**Açıklama**: 100 epoch eğitim sonrası test sonuçlarını değerlendirir.

**Çalıştırma**:
```bash
python models/yolov11/yolov11m/yolo11m_test_sonuc100.py
```

###### `models/yolov11/yolov11m/yolov11m_100_test_sonuc.py`
**Açıklama**: 100 epoch modelinin test sonuçlarını gösterir.

**Çalıştırma**:
```bash
python models/yolov11/yolov11m/yolov11m_100_test_sonuc.py
```

##### YOLOv11 Nano (n) Dosyaları

###### `models/yolov11/yolov11n/yolo11n_egitim_nano.py`
**Açıklama**: YOLOv11 nano modelini eğitir. Hafif ve hızlı model için.

**Çalıştırma**:
```bash
python models/yolov11/yolov11n/yolo11n_egitim_nano.py
```
**Parametreler**: 50 epoch, 512px, batch=8.

###### `models/yolov11/yolov11n/yolo11n_analiz.py`
**Açıklama**: YOLOv11n model analizini yapar.

**Çalıştırma**:
```bash
python models/yolov11/yolov11n/yolo11n_analiz.py
```

###### `models/yolov11/yolov11n/yolo11n_test_sonuc.py`
**Açıklama**: YOLOv11n test sonuçlarını gösterir.

**Çalıştırma**:
```bash
python models/yolov11/yolov11n/yolo11n_test_sonuc.py
```

###### `models/yolov11/yolov11n/yolo11n_model_export.py`
**Açıklama**: YOLOv11n modelini dışa aktarır (ONNX vb.).

**Çalıştırma**:
```bash
python models/yolov11/yolov11n/yolo11n_model_export.py
```

##### YOLOv11 Small (s) Dosyaları

###### `models/yolov11/yolov11s/yolo11s_egitim_small.py`
**Açıklama**: YOLOv11 small modelini eğitir. Nano ve medium arası performans için.

**Çalıştırma**:
```bash
python models/yolov11/yolov11s/yolo11s_egitim_small.py
```
**Parametreler**: 50 epoch, 512px, batch=4 (VRAM sınırlaması için).

###### `models/yolov11/yolov11s/yolo11s_model_analizi_small.py`
**Açıklama**: YOLOv11s model analizini yapar.

**Çalıştırma**:
```bash
python models/yolov11/yolov11s/yolo11s_model_analizi_small.py
```

###### `models/yolov11/yolov11s/yolo11s_test_sonuc_small.py`
**Açıklama**: YOLOv11s test sonuçlarını görselleştirir.

**Çalıştırma**:
```bash
python models/yolov11/yolov11s/yolo11s_test_sonuc_small.py
```

### Veri ve Yapılandırma Dosyaları

#### `data.yaml`
**Açıklama**: YOLO eğitim için veri seti yapılandırma dosyası. Train, valid, test yolları ve sınıf isimlerini içerir.

#### `calibration_image_sample_data_20x128x128x3_float32.npy`
**Açıklama**: TFLite dönüştürme için kalibrasyon verisi. Model optimizasyonu için kullanılır.

## 🚀 Kullanım

### 1. Sistem Kontrolü
Öncelikle sistem ve GPU'nun hazır olduğunu kontrol edin:
```bash
python gpu_kontrol.py
```

### 2. Model Eğitimi
İstediğiniz modeli eğitmek için ilgili eğitim dosyasını çalıştırın. Örneğin YOLOv11 nano için:
```bash
python models/yolov11/yolov11n/yolov11n_egitim.py  # (Dosya mevcut değilse benzer şekilde oluşturun)
```

### 3. Model Testi ve Analizi
Eğitim sonrası modeli test edin:
```bash
python models/yolov11/yolov11n/yolov11n_test_sonuc.py
```

### 4. Model Karşılaştırması
Tüm modelleri karşılaştırmak için:
```bash
python tum_modeller_karsilastirma.py
```

### 5. Model Dönüştürme
Mobil cihazlarda kullanmak için TFLite'e dönüştürün:
```bash
python export_onnx_only.py
python convert_onnx_to_tflite.py
```

## 📊 Sonuçlar

Eğitim ve test sonuçları `runs/detect/` klasöründe saklanır. Her model için ayrı klasör bulunur:
- `yolov11m_v1/`: YOLOv11 medium model sonuçları
- `yolov11n_v1/`: YOLOv11 nano model sonuçları
- vb.

## 📝 Notlar

- Eğitim süresi model büyüklüğüne ve donanıma bağlı olarak değişir (nano modeller ~1-2 saat, medium modeller ~4-6 saat)
- GPU kullanımı şiddetle önerilir, CPU ile eğitim çok yavaş olacaktır
- Veri seti cam tespiti için optimize edilmiştir
- Model karşılaştırması için tüm modellerin eğitilmiş olması gerekir

## 🤝 Katkıda Bulunma

1. Fork edin
2. Feature branch oluşturun (`git checkout -b feature/yeni-ozellik`)
3. Değişikliklerinizi commit edin (`git commit -am 'Yeni özellik eklendi'`)
4. Branch'inizi push edin (`git push origin feature/yeni-ozellik`)
5. Pull Request oluşturun

## 📄 Lisans

Bu proje açık kaynak kodludur. Detaylar için LICENSE dosyasına bakın.

## 📧 İletişim

Sorularınız için issue açabilir veya [tgyylcn22@outlook.com] adresinden iletişime geçebilirsiniz.