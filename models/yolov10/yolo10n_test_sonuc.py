from ultralytics import YOLO
import cv2
import os
import matplotlib.pyplot as plt
import random

def main():
    # 1. YOLOv10 Modelini Yükle
    # Klasör adı: yolov10n_nms_free
    model_path = r'runs/detect/yolov10n_nms_free/weights/best.pt'
    
    if not os.path.exists(model_path):
        print("❌ HATA: Model dosyası bulunamadı!")
        print("Önce '12_egitim_yolov10.py' dosyasını çalıştır.")
        return

    print(f"🧠 YOLOv10n (NMS-Free) Yükleniyor: {model_path}")
    model = YOLO(model_path)

    # 2. Test Klasörü
    test_images_path = r"C:\YAM435_Proje\test\images" 

    if not os.path.exists(test_images_path):
        print("❌ Test klasörü bulunamadı.")
        return

    # 3. Rastgele Resim Seç ve Tahmin Et
    print("🕵️ YOLOv10 Tahminleri Yapılıyor...")
    
    all_images = [os.path.join(test_images_path, x) for x in os.listdir(test_images_path) if x.endswith(('.jpg', '.png'))]
    selected_images = random.sample(all_images, 5)

    for img_path in selected_images:
        # Tahmin (conf=0.25)
        results = model.predict(img_path, conf=0.25, imgsz=512)
        
        # Sonucu Çiz
        result_array = results[0].plot(line_width=2) 
        
        # Ekrana Bas
        plt.figure(figsize=(10, 8))
        plt.imshow(cv2.cvtColor(result_array, cv2.COLOR_BGR2RGB))
        plt.title(f"YOLOv10n Tahmini: {os.path.basename(img_path)}")
        plt.axis('off')
        plt.show() 

    print("🎉 Test Tamamlandı!")

if __name__ == '__main__':
    main()