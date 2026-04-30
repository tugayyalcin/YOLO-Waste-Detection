from ultralytics import YOLO
import os

def main():
    # Model yolun (Eğittiğin v11n modeli)
    model_path = r'runs/detect/yolov11n_v1/weights/best.pt'
    
    if not os.path.exists(model_path):
        print("❌ HATA: Model dosyası bulunamadı!")
        return

    print(f"🔄 Model Yükleniyor: {model_path}")
    model = YOLO(model_path)

    print("📱 Mobile Dönüştürme (NO NMS) Başlıyor...")

    # KRİTİK DEĞİŞİKLİK: nms=False yapıyoruz (Varsayılan zaten False'tur ama emin olalım)
    # flutter_vision kütüphanesi RAW (Ham) çıktı ister.
    path = model.export(
        format='tflite', 
        imgsz=512, 
        int8=False,   
        nms=False     # <--- İŞTE ÇÖZÜM BURASI! False olmalı.
    )

    print(f"\n✅ YENİ TFLITE HAZIR!")
    print(f"Dosya: {path}")

if __name__ == '__main__':
    main()