from ultralytics import YOLO
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import os

def main():
    # 1. SMALL Modeli Yükle
    # '7_egitim_small.py' sonucunda oluşan en iyi modeli alıyoruz.
    model_path = r'runs\detect\yolov11s_upgrade\weights\best.pt'
    
    if not os.path.exists(model_path):
        print("❌ HATA: Model dosyası bulunamadı!")
        print(f"Aranan yol: {model_path}")
        print("Lütfen önce '7_egitim_small.py' dosyasını çalıştır.")
        return

    print(f"🧠 YOLOv11s (Small) Yükleniyor: {model_path}")
    model = YOLO(model_path)

    # 2. Veri Yolu
    DATA_PATH = r"C:\YAM435_Proje\data.yaml"

    print("📊 Small Model Analizi Başlıyor...")

    # 3. Validation (Doğrulama) Modunu Çalıştır
    metrics = model.val(
        data=DATA_PATH,
        split='test',    # Test verisini kullan
        imgsz=512,       
        batch=4,         # Small model için batch düşük kalsın (VRAM güvenliği)
        plots=True,      # Grafikleri çiz (Confusion Matrix vb.)
        device=0,        
        name='yolov11s_analiz' # Sonuçların kaydedileceği YENİ klasör
    )

    # 4. Sayısal Sonuçları Yazdır
    print("\n" + "="*40)
    print("🏆 SMALL MODEL KARNESİ")
    print("="*40)
    print(f"🎯 mAP50 (Genel Başarı): %{metrics.box.map50 * 100:.2f}")
    print(f"🎯 mAP50-95 (Zorlu Başarı): %{metrics.box.map * 100:.2f}")
    print(f"📏 Precision (Keskinlik): %{metrics.box.mp * 100:.2f}")
    print(f"🔍 Recall (Yakalama): %{metrics.box.mr * 100:.2f}")
    print("="*40)

    # 5. Confusion Matrix'i Ekrana Bas
    save_dir = metrics.save_dir 
    cm_path = os.path.join(save_dir, 'confusion_matrix.png')
    
    if os.path.exists(cm_path):
        print(f"\n✅ Analiz dosyaları şuraya kaydedildi: {save_dir}")
        print("🖼️ Small Model Confusion Matrix gösteriliyor...")
        
        img = mpimg.imread(cm_path)
        plt.figure(figsize=(10, 8))
        plt.imshow(img)
        plt.title("YOLOv11s Confusion Matrix")
        plt.axis('off')
        plt.show()
    else:
        print("⚠️ Confusion Matrix dosyası bulunamadı.")

if __name__ == '__main__':
    main()