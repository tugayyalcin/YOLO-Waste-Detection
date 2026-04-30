from ultralytics import YOLO
import cv2
import os
import matplotlib.pyplot as plt
import random
import torch

def main():
    # 1. YENİ EĞİTİLEN MODELİ YÜKLE (100 Epoch)
    # Klasör ismini 'yolov11m_100e' olarak güncellemiştik
    model_path = r'runs/detect/yolov11m_100e/weights/best.pt'
    
    if not os.path.exists(model_path):
        print(f"❌ HATA: Model dosyası henüz oluşmamış!\n{model_path}")
        print("Eğitimin bitmesini beklemen gerekiyor.")
        return

    print(f"🧠 YOLOv11m (100 Epoch) Yükleniyor... ({torch.cuda.get_device_name(0)})")
    model = YOLO(model_path)

    # 2. TEST KLASÖRÜ
    test_images_path = r"test/images" 
    
    if not os.path.exists(test_images_path):
        print("❌ Test klasörü bulunamadı.")
        return

    # 3. RASTGELE RESİM SEÇ
    all_images = [os.path.join(test_images_path, x) for x in os.listdir(test_images_path) if x.endswith(('.jpg', '.png'))]
    selected_images = random.sample(all_images, min(5, len(all_images)))

    print("🕵️ 100 Epochluk Model Tahmin Yapıyor...")

    for img_path in selected_images:
        # Tahmin Yap
        # conf=0.40 -> Kendine güveni %40'tan azsa çizmesin.
        results = model.predict(img_path, conf=0.40, imgsz=512, device=0)
        
        # Çizim
        result_array = results[0].plot(line_width=3, font_size=1.2) 
        
        # Göster
        plt.figure(figsize=(10, 8))
        plt.imshow(cv2.cvtColor(result_array, cv2.COLOR_BGR2RGB))
        plt.title(f"100 Epoch Sonucu: {os.path.basename(img_path)}")
        plt.axis('off')
        plt.show()

    print("🎉 Görsel Test Tamamlandı!")

if __name__ == '__main__':
    main()