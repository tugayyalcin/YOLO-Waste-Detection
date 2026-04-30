from ultralytics import YOLO
import torch

def main():
    # 1. GPU Temizliği (Hayati önem taşıyor!)
    torch.cuda.empty_cache()

    # 2. MODEL: YOLOv11 SMALL (s)
    # 'n' yerine 's' seçiyoruz. Daha zeki ama daha ağır.
    print("🛠️ Yükseltme Yapılıyor: YOLOv11s (Small)...")
    model = YOLO('yolo11s.pt') 

    # 3. Veri Yolu
    DATA_PATH = r"C:\YAM435_Proje\data.yaml" 

    print(f"🚀 YOLOv11s Eğitimi Başlıyor (Low VRAM Mode)")
    
    # 4. EĞİTİM
    results = model.train(
        data=DATA_PATH,   
        epochs=50,        
        imgsz=512,        
        batch=4,          # DİKKAT: Small model 4GB VRAM'i doldurur. 8 yaparsan çöker.
        device=0,         
        workers=0,        
        name='yolov11s_upgrade', # Klasör adı
        exist_ok=True,
        plots=True        
    )

    print("\n✅ Small Model Eğitimi Bitti!")
    print("Sonuçlar: runs/detect/yolov11s_upgrade")

if __name__ == '__main__':
    main()