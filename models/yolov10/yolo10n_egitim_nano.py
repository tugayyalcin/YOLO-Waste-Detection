from ultralytics import YOLO
import torch

def main():
    torch.cuda.empty_cache()

    # 1. MODEL: YOLOv10 Nano
    # NMS-Free (Non-Maximum Suppression gerektirmeyen) model
    print("🛠️ Devrimci Model Hazırlanıyor: YOLOv10n...")
    
    # Ultralytics v10'u destekler, otomatik indirir.
    model = YOLO('yolov10n.pt') 

    DATA_PATH = r"C:\YAM435_Proje\data.yaml" 

    print(f"🚀 YOLOv10n Eğitimi Başlıyor!")
    
    results = model.train(
        data=DATA_PATH,   
        epochs=50,        
        imgsz=512,        
        batch=8,          # 3050 için güvenli
        device=0,         
        workers=0,        
        name='yolov10n_nms_free', # Klasör adı
        exist_ok=True,
        plots=True        
    )

    print("\n✅ YOLOv10 Eğitimi Bitti!")

if __name__ == '__main__':
    main()