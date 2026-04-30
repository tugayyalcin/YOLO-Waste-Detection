from ultralytics import YOLO
import cv2
import os
import matplotlib.pyplot as plt
import random
import torch

def main():
    # 1. EĞİTTİĞİN MODELİ YÜKLE
    # Eğer klasör ismin farklıysa (yolov11m_v2 gibi) burayı düzelt.
    model_path = r'runs/detect/yolov11m_v1/weights/best.pt'
    
    if not os.path.exists(model_path):
        print(f"❌ HATA: Model dosyası bulunamadı!\n{model_path}")
        return

    print(f"🧠 YOLOv11m Yükleniyor... ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    model = YOLO(model_path)

    # 2. TEST GÖRSELLERİNİN YERİ
    test_images_path = r"test/images"  # Veya 'valid/images'
    
    if not os.path.exists(test_images_path):
        print(f"❌ Klasör bulunamadı: {test_images_path}")
        return

    # 3. RASTGELE 5 RESİM SEÇ VE TAHMİN ET
    all_images = [os.path.join(test_images_path, x) for x in os.listdir(test_images_path) if x.endswith(('.jpg', '.png', '.jpeg'))]
    
    if len(all_images) == 0:
        print("❌ Klasörde resim yok!")
        return

    selected_images = random.sample(all_images, min(5, len(all_images)))

    print("🕵️ Analiz Başlıyor...")

    for img_path in selected_images:
        # Tahmin Yap (Conf: %25 üzerini göster)
        # imgsz=512 (Eğitimdeki boyutu kullanmalıyız)
        results = model.predict(img_path, conf=0.40, imgsz=512, device=0)
        
        # Sonucu Çiz (Render)
        result_array = results[0].plot(line_width=3, font_size=1.2) 
        
        # Ekrana Bas (Matplotlib BGR->RGB ister)
        plt.figure(figsize=(10, 8))
        plt.imshow(cv2.cvtColor(result_array, cv2.COLOR_BGR2RGB))
        plt.title(f"Tahmin: {os.path.basename(img_path)}")
        plt.axis('off')
        plt.show()

    print("🎉 Test Tamamlandı!")

if __name__ == '__main__':
    main()