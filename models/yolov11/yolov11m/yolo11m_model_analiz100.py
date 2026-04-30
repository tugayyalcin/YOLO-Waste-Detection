from ultralytics import YOLO
import multiprocessing
import os

def main():
    # 1. 100 EPOCHLUK MODELİ YÜKLE
    model_path = r'runs/detect/yolov11m_100e/weights/best.pt'
    
    if not os.path.exists(model_path):
        print("❌ Model dosyası bulunamadı. Eğitim bitti mi?")
        return

    print(f"📊 Analiz Başlıyor: {model_path}")
    model = YOLO(model_path)

    # 2. DOĞRULAMA (TEST VERİSİYLE)
    metrics = model.val(
        data='data.yaml',
        imgsz=512,
        batch=8,
        device=0,
        split='test',  # Test verisiyle sına (En dürüst sonuç)
        name='yolov11m_100e_analiz' # Sonuçlar buraya kaydedilecek
    )

    # 3. KARNEYİ YAZDIR
    print("\n" + "="*50)
    print("🏆 MODEL KARNESİ (YOLOv11m - 100 Epoch)")
    print("="*50)
    print(f"🎯 mAP50 (Genel Başarı): %{metrics.box.map50 * 100:.2f}")
    print(f"🎯 mAP50-95 (Hassas Başarı): %{metrics.box.map * 100:.2f}")
    print(f"💎 Precision: %{metrics.box.mp * 100:.2f}")
    print(f"🔍 Recall: %{metrics.box.mr * 100:.2f}")
    print("="*50)
    print(f"📂 Confusion Matrix şu klasörde: runs/detect/yolov11m_100e_analiz")

if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()