from ultralytics import YOLO
import os

def main():
    # 1. En İyi Modelini Seç (YOLOv11n - Şampiyonumuz)
    model_path = r'runs/detect/yolov11n_v1/weights/best.pt'
    
    if not os.path.exists(model_path):
        print("❌ HATA: Model dosyası bulunamadı!")
        return

    print(f"🔄 Model Yükleniyor: {model_path}")
    model = YOLO(model_path)

    print("📱 Mobile Dönüştürme (Export) Başlıyor...")
    print("Bu işlem, bilgisayarın hızına göre biraz sürebilir...")

    # 2. Export İşlemi (TFLite Formatı)
    # imgsz=512 -> Eğitimde 512 kullandığımız için burada da 512 şart.
    # int8=True -> Modeli daha da küçültür ve hızlandırır (Quantization).
    # Ancak bazen başarıyı düşürebilir. Şimdilik standart (float32/16) export alalım.
    
    path = model.export(
        format='tflite', 
        imgsz=512, 
        int8=False,   # Hızlanmak istersen True yapabilirsin ama hassasiyet düşebilir.
        nms=True      # NMS işlemini modelin içine göm (Mobilde kod yazmaktan kurtarır)
    )

    print(f"\n✅ DÖNÜŞÜM TAMAMLANDI!")
    print(f"Yeni dosyan şurada: {path}")
    print("Sonu '.tflite' ile biten dosyayı alıp telefona atacağız.")

if __name__ == '__main__':
    main()