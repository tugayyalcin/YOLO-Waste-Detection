from ultralytics import YOLO
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import os

def main():
    # 1. MODELİ YÜKLE
    # '16_egitim_yolov5.py' dosyasının çıktısı olan klasör
    model_path = r'runs\detect\yolov5nu_klasik\weights\best.pt'
    
    if not os.path.exists(model_path):
        print("❌ HATA: Model dosyası bulunamadı!")
        print("Lütfen önce '16_egitim_yolov5.py' dosyasını çalıştır.")
        return

    print(f"🧠 YOLOv5nu (Klasik) Analiz Ediliyor: {model_path}")
    model = YOLO(model_path)

    # 2. Veri Yolu
    DATA_PATH = r"C:\YAM435_Proje\data.yaml"

    print("📊 YOLOv5nu Detaylı Analizi Başlıyor...")

    # 3. Validation (Doğrulama) Modunu Çalıştır
    metrics = model.val(
        data=DATA_PATH,
        split='test',    # Test verisini kullan
        imgsz=512,       
        batch=8,         
        plots=True,      # Confusion Matrix çiz
        device=0,        
        name='yolov5nu_analiz' # Yeni klasör adı
    )

    # 4. Sayısal Sonuçları Yazdır
    print("\n" + "="*40)
    print("🏆 YOLOv5nu (ESKİ EFSANE) KARNESİ")
    print("="*40)
    print(f"🎯 mAP50 (Genel Başarı): %{metrics.box.map50 * 100:.2f}")
    print(f"📏 Precision (Keskinlik): %{metrics.box.mp * 100:.2f}")
    print(f"🔍 Recall (Yakalama): %{metrics.box.mr * 100:.2f}")
    print("="*40)

    # 5. Confusion Matrix Göster
    save_dir = metrics.save_dir 
    cm_path = os.path.join(save_dir, 'confusion_matrix.png')
    
    if os.path.exists(cm_path):
        print(f"\n✅ Analiz dosyaları şuraya kaydedildi: {save_dir}")
        print("🖼️ YOLOv5 Confusion Matrix açılıyor...")
        
        img = mpimg.imread(cm_path)
        plt.figure(figsize=(10, 8))
        plt.imshow(img)
        plt.title("YOLOv5nu Confusion Matrix")
        plt.axis('off')
        plt.show()
    else:
        print("⚠️ Confusion Matrix dosyası bulunamadı.")

if __name__ == '__main__':
    main()