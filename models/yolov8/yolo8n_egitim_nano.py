from ultralytics import YOLO
import torch

def main():
    # 1. GPU Önbelleğini Temizle (Çakışma olmasın)
    torch.cuda.empty_cache()

    # 2. RAKİP MODEL: YOLOv8 Nano
    # Ultralytics kütüphanesi otomatik olarak v8 modelini indirir.
    print("🛠️ Rakip Model Hazırlanıyor: YOLOv8n...")
    model = YOLO('yolov8n.pt') 

    # 3. Veri Yolu (Senin bilgisayarındaki sabit yol)
    DATA_PATH = r"C:\YAM435_Proje\data.yaml" 

    print(f"🚀 YOLOv8n Eğitimi Başlıyor! Hedef: {DATA_PATH}")
    print("⚙️ Ayarlar: 512px, Batch 8, 50 Epoch (Adil Karşılaştırma Modu)")
    
    # 4. EĞİTİMİ BAŞLAT
    results = model.train(
        data=DATA_PATH,   
        epochs=50,        # Eşit şartlar için 50
        imgsz=512,        # Eşit şartlar için 512
        batch=8,          # Nano model hafif olduğu için 8 kaldırır (Hata verirse 4 yap)
        device=0,         # RTX 3050
        workers=0,        # Windows için güvenli mod
        name='yolov8n_rakip', # Sonuçlar bu klasöre gidecek
        exist_ok=True,
        plots=True        # Grafikleri çiz
    )

    print("\n✅ YOLOv8 Eğitimi Bitti!")
    print("Sonuçlar şurada: runs/detect/yolov8n_rakip")

if __name__ == '__main__':
    main()