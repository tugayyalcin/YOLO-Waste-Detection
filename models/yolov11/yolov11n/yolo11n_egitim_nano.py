from ultralytics import YOLO
import torch

def main():
    # 1. GPU Temizliği (Hata önlemek için)
    torch.cuda.empty_cache()

    # 2. Modeli Seç (YOLOv11 Nano)
    print("🛠️ YOLOv11n Hazırlanıyor...")
    model = YOLO('yolo11n.pt')  

    # 3. Veri Yolu (KENDİ YOLUNU KONTROL ET)
    # data.yaml dosyasının tam yolunu buraya yaz
    DATA_PATH = r"C:\YAM435_Proje\data.yaml" 

    print(f"🚀 Eğitim Başlıyor: {DATA_PATH}")
    print("⚙️ Ayarlar: 512px, Batch 8, 50 Epoch (RTX 3050 Optimized)")
    
    # 4. Eğitimi Başlat
    results = model.train(
        data=DATA_PATH,   
        epochs=50,        # 50 Tur
        imgsz=512,        # Resim Boyutu
        batch=8,          # 4GB VRAM için güvenli değer (Hata alırsan 4 yap)
        device=0,         # Ekran kartı
        workers=0,        # Windows çökmesini önler
        name='yolov11n_v1', # Sonuç klasörünün adı (Bunu unutma!)
        exist_ok=True,     # Klasör varsa üzerine yaz
        plots=True         # Eğitim grafiklerini kaydet
    )

    print("\n✅ EĞİTİM BİTTİ!")
    print("Modelin şuraya kaydedildi: runs/detect/yolov11n_v1/weights/best.pt")

if __name__ == '__main__':
    main()