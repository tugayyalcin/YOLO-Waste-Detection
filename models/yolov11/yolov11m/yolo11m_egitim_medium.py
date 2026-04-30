from ultralytics import YOLO
import torch
import multiprocessing

def main():
    # 1. GPU KONTROLÜ
    # GPU'nun göründüğünden emin olalım.
    if torch.cuda.is_available():
        print(f"✅ GPU Algılandı: {torch.cuda.get_device_name(0)}")
        print(f"✅ VRAM Durumu: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    else:
        print("❌ UYARI: GPU bulunamadı! İşlemci (CPU) kullanılacak, bu çok yavaş olabilir.")

    # 2. MODEL YÜKLEME
    # YOLOv11 Medium modelini indiriyoruz.
    print("🔄 YOLOv11m (Medium) Modeli Yükleniyor...")
    model = YOLO("yolo11m.pt") 

    # 3. EĞİTİMİ BAŞLAT
    # RTX 3050 İçin Optimize Edilmiş Ayarlar
    print("🚀 Eğitim Başlıyor...")
    
    model.train(
        data="data.yaml",   # Veri seti ayar dosyan
        epochs=50,          # 50 Epoch medium model için genelde yeterlidir (çabuk öğrenir)
        imgsz=512,          # Mobil uyumluluk için 512x512 idealdir
        
        # --- DONANIM AYARLARI (KRİTİK) ---
        batch=8,            # RTX 3050 için güvenli sınır. (Hata alırsan bunu 4 yap)
        device=0,           # GPU kullanımı (0. kart)
        workers=4,          # Windows'ta veri yükleme hatası olmaması için düşük tutuyoruz
        
        name="yolov11m_v1", # Çıktı klasörünün adı
        exist_ok=True,      # Klasör varsa üzerine yaz
        amp=True            # Otomatik Karışık Hassasiyet (Hızı artırır, belleği azaltır)
    )

    print("🎉 Eğitim Tamamlandı!")
    print(f"En iyi model şurada: runs/detect/yolov11m_v1/weights/best.pt")

if __name__ == '__main__':
    # Windows'ta multiprocessing hatasını önlemek için bu blok şarttır.
    multiprocessing.freeze_support()
    main()