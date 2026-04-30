from ultralytics import YOLO
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import os

def main():
    # 1. Eğitilmiş Modeli Yükle
    # '3_egitim_nano.py' sonucunda oluşan en iyi modeli alıyoruz.
    # Eğer klasör ismin farklıysa burayı düzelt!
    model_path = r'runs\detect\yolov11n_v1\weights\best.pt'
    
    if not os.path.exists(model_path):
        print("❌ HATA: Model dosyası bulunamadı!")
        print(f"Aranan yol: {model_path}")
        return

    print(f"🧠 Model Yükleniyor: {model_path}")
    model = YOLO(model_path)

    # 2. Veri Yolu
    DATA_PATH = r"C:\YAM435_Proje\data.yaml"

    print("📊 Detaylı Analiz ve Metrik Çıkarımı Başlıyor...")
    print("Bu işlem test verisindeki tüm resimleri tarayacağı için biraz sürebilir...")

    # 3. Validation (Doğrulama) Modunu Çalıştır
    # split='test' -> Test klasöründeki verileri kullanır
    # plots=True   -> Confusion Matrix ve Eğrileri (F1, PR) kaydetmesi için şart
    metrics = model.val(
        data=DATA_PATH,
        split='test',    # Test verisini kullan
        imgsz=512,       # Eğitimdeki boyutla aynı olsun
        batch=8,
        plots=True,      # Grafikleri çiz
        device=0,        # GPU kullan
        name='yolov11n_analiz' # Sonuçların kaydedileceği klasör
    )

    # 4. Sayısal Sonuçları Yazdır
    print("\n" + "="*40)
    print("🏆 MODEL PERFORMANS KARNESİ")
    print("="*40)
    print(f"🎯 mAP50 (Genel Başarı): %{metrics.box.map50 * 100:.2f}")
    print(f"🎯 mAP50-95 (Zorlu Başarı): %{metrics.box.map * 100:.2f}")
    print(f"📏 Precision (Keskinlik): %{metrics.box.mp * 100:.2f}")
    print(f"🔍 Recall (Yakalama): %{metrics.box.mr * 100:.2f}")
    
    # F1 Skoru doğrudan tek bir sayı olarak verilmez (eşiğe göre değişir),
    # ama F1_curve.png grafiğinde zirve noktasını görebilirsin.
    print("="*40)

    # 5. Confusion Matrix'i Ekrana Bas
    # Ultralytics sonuçları 'runs/detect/yolov11n_analiz' klasörüne kaydeder.
    save_dir = metrics.save_dir # Kayıt klasörünü otomatik bulur
    cm_path = os.path.join(save_dir, 'confusion_matrix.png')
    
    if os.path.exists(cm_path):
        print(f"\n✅ Analiz dosyaları şuraya kaydedildi: {save_dir}")
        print("🖼️ Confusion Matrix gösteriliyor...")
        
        img = mpimg.imread(cm_path)
        plt.figure(figsize=(10, 8))
        plt.imshow(img)
        plt.title("Confusion Matrix (Karmaşıklık Matrisi)")
        plt.axis('off')
        plt.show()
    else:
        print("⚠️ Confusion Matrix dosyası bulunamadı. Lütfen klasörü kontrol et.")

    print("\n💡 İPUCU: Klasörde şunları da bulacaksın:")
    print("   - F1_curve.png (F1 Skoru Eğrisi)")
    print("   - PR_curve.png (Precision-Recall Eğrisi)")
    print("   - P_curve.png / R_curve.png")

if __name__ == '__main__':
    main()