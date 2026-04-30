from ultralytics import YOLO
import cv2
import os
import matplotlib.pyplot as plt
import random

def main():
    # 1. YOLOv5 Modelini Yükle
    model_path = r'runs/detect/yolov5nu_klasik/weights/best.pt'
    
    if not os.path.exists(model_path):
        print("❌ HATA: Model dosyası bulunamadı!")
        return

    print(f"🧠 YOLOv5nu (Klasik) Yükleniyor: {model_path}")
    model = YOLO(model_path)

    # 2. Test Klasörü
    test_images_path = r"C:\YAM435_Proje\test\images" 
    if not os.path.exists(test_images_path):
        print("❌ Test klasörü bulunamadı.")
        return

    # 3. Rastgele Resim Seç ve Tahmin Et
    print("🕵️ YOLOv5 Tahminleri Yapılıyor...")
    all_images = [os.path.join(test_images_path, x) for x in os.listdir(test_images_path) if x.endswith(('.jpg', '.png'))]
    selected_images = random.sample(all_images, 5)

    for img_path in selected_images:
        results = model.predict(img_path, conf=0.25, imgsz=512)
        result_array = results[0].plot(line_width=2) 
        
        plt.figure(figsize=(10, 8))
        plt.imshow(cv2.cvtColor(result_array, cv2.COLOR_BGR2RGB))
        plt.title(f"YOLOv5nu Tahmini: {os.path.basename(img_path)}")
        plt.axis('off')
        plt.show() 

    print("🎉 Test Tamamlandı!")

if __name__ == '__main__':
    main()