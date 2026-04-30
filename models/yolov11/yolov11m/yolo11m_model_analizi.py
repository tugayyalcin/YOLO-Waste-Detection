from ultralytics import YOLO
import multiprocessing

def main():
    # 1. MODELİ YÜKLE
    model_path = r'runs/detect/yolov11m_v1/weights/best.pt'
    print(f"📊 Model Analizi Başlıyor: {model_path}")
    
    model = YOLO(model_path)

    # 2. DOĞRULAMA (VALIDATION) BAŞLAT
    # split='test' -> Test klasöründeki hiç görülmemiş verileri kullanır.
    metrics = model.val(
        data='data.yaml',
        imgsz=512,
        batch=8,       # 3050 için uygun
        device=0,      # GPU
        split='test',  # 'val' yerine 'test' verisiyle sına (daha gerçekçi)
        name='yolov11m_analiz'
    )

    # 3. SONUÇLARI YAZDIR
    print("\n" + "="*40)
    print("🏆 MODEL KARNESİ (YOLOv11m)")
    print("="*40)
    print(f"🎯 mAP50 (Genel Başarı): %{metrics.box.map50 * 100:.2f}")
    print(f"🎯 mAP50-95 (Hassas Başarı): %{metrics.box.map * 100:.2f}")
    print(f"💎 Precision (Hata Yapmama): %{metrics.box.mp * 100:.2f}")
    print(f"🔍 Recall (Kaçırmama): %{metrics.box.mr * 100:.2f}")
    print("="*40)
    print("📂 Detaylı grafikler (Confusion Matrix vb.) şuraya kaydedildi:")
    print(f"runs/detect/yolov11m_analiz")

if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()