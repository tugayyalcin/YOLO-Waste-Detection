from ultralytics import YOLO
import torch

def main():
    # 1. GPU Temizliği
    torch.cuda.empty_cache()

    # 2. MODEL: YOLOv5 Nano (Modernize Edilmiş Efsane)
    # Ultralytics kütüphanesi eski v5'i 'v5nu' adıyla destekler.
    print("🛠️ Tarihsel Karşılaştırma Modeli: YOLOv5nu...")
    model = YOLO('yolov5nu.pt') 

    DATA_PATH = r"C:\YAM435_Proje\data.yaml" 

    print(f"🚀 YOLOv5nu Eğitimi Başlıyor!")
    
    results = model.train(
        data=DATA_PATH,   
        epochs=50,        # Diğerleriyle eşit şartlar
        imgsz=512,        
        batch=8,          # 3050 için uygun
        device=0,         
        workers=0,        
        name='yolov5nu_klasik', 
        exist_ok=True,
        plots=True        
    )

    print("\n✅ YOLOv5 Eğitimi Bitti!")
    print("Sonuçlar: runs/detect/yolov5nu_klasik")

if __name__ == '__main__':
    main()