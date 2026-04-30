from ultralytics import YOLO
import os

def main():
    # SENİN VERDİĞİN DOSYA YOLU (YOLOv11s)
    model_path = r'C:\YAM435_Proje\runs\detect\yolov11m_v1\weights\best.pt'
    
    if not os.path.exists(model_path):
        print(f"❌ HATA: Dosya bulunamadı!\n{model_path}")
        return

    print(f"🔄 Model Yükleniyor (YOLOv11s): {model_path}")
    model = YOLO(model_path)

    print("🚀 ONNX Dönüştürme Başlıyor (NMS Yok)...")

    # KRİTİK AYARLAR:
    # nms=False -> Flutter tarafında kendi filtremizi yazdık, o yüzden False.
    # opset=12  -> Mobil uyumluluk için en kararlı sürüm.
    path = model.export(
        format='onnx', 
        imgsz=512, 
        nms=False,
        opset=12
    )

    print(f"\n✅ ONNX DOSYASI HAZIR: {path}")

if __name__ == '__main__':
    main()