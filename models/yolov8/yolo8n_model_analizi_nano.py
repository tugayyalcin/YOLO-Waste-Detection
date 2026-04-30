from ultralytics import YOLO
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import os

def main():
    # 1. YOLOv8 Modeli Yükle
    model_path = r'runs\detect\yolov8n_rakip\weights\best.pt'
    
    if not os.path.exists(model_path):
        print("❌ HATA: Model dosyası bulunamadı!")
        return

    print(f"🧠 YOLOv8n Analiz Ediliyor: {model_path}")
    model = YOLO(model_path)

    # 2. Veri Yolu
    DATA_PATH = r"C:\YAM435_Proje\data.yaml"

    print("📊 YOLOv8n Detaylı Analizi Başlıyor...")

    # 3. Validation Modu
    metrics = model.val(
        data=DATA_PATH,
        split='test',    
        imgsz=512,       
        batch=8,         # Nano olduğu için 8 kaldırır
        plots=True,      # Confusion Matrix çiz
        device=0,        
        name='yolov8n_analiz' # Kayıt klasörü
    )

    # 4. Sonuçları Yazdır
    print("\n" + "="*40)
    print("🏆 YOLOv8n (ESKİ KRAL) KARNESİ")
    print("="*40)
    print(f"🎯 mAP50: %{metrics.box.map50 * 100:.2f}")
    print(f"📏 Precision: %{metrics.box.mp * 100:.2f}")
    print(f"🔍 Recall: %{metrics.box.mr * 100:.2f}")
    print("="*40)

    # 5. Confusion Matrix Göster
    save_dir = metrics.save_dir 
    cm_path = os.path.join(save_dir, 'confusion_matrix.png')
    
    if os.path.exists(cm_path):
        print("🖼️ YOLOv8 Confusion Matrix açılıyor...")
        img = mpimg.imread(cm_path)
        plt.figure(figsize=(10, 8))
        plt.imshow(img)
        plt.title("YOLOv8n Confusion Matrix")
        plt.axis('off')
        plt.show()

if __name__ == '__main__':
    main()