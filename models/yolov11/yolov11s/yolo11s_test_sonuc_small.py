from ultralytics import YOLO
import cv2
import os
import matplotlib.pyplot as plt
import random

def main():
    # 1. SMALL MODELİ YÜKLE
    # Klasör isminin 'yolov11s_upgrade' olduğundan emin ol
    model_path = r'runs/detect/yolov11s_upgrade/weights/best.pt'
    
    if not os.path.exists(model_path):
        print("❌ HATA: Model dosyası bulunamadı!")
        print(f"Aranan yol: {model_path}")
        print("Önce '7_egitim_small.py' kodunu çalıştırıp eğitimi bitirmelisin.")
        return

    print(f"🧠 YOLOv11s (Small) Yükleniyor: {model_path}")
    model = YOLO(model_path)

    # 2. Test Klasörünü Belirle
    test_images_path = r"C:\YAM435_Proje\test\images" 

    if not os.path.exists(test_images_path):
        print("❌ Test klasörü bulunamadı. Lütfen yolu kontrol et.")
        return

    # 3. Rastgele 5-10 Resim Seç ve Tahmin Et
    print("🕵️ Small Model Tahminleri Yapılıyor...")
    
    all_images = [os.path.join(test_images_path, x) for x in os.listdir(test_images_path) if x.endswith(('.jpg', '.png'))]
    
    # Rastgele 5 resim seçelim ki her çalıştırdığında farklı örnekler gör
    selected_images = random.sample(all_images, 5)

    for img_path in selected_images:
        # Tahmin (conf=0.25 üzerini göster)
        # Small model daha keskin olduğu için conf değerini 0.40 yapıp 
        # sadece çok emin olduklarını da gösterebilirsin. Şimdilik standart 0.25 kalsın.
        results = model.predict(img_path, conf=0.25, imgsz=512)
        
        # Sonucu Görselleştir (Plot)
        # line_width=2 -> Kutuların çizgi kalınlığı
        result_array = results[0].plot(line_width=2, font_size=1.0) 
        
        # Matplotlib ile Ekrana Bas
        plt.figure(figsize=(10, 8))
        plt.imshow(cv2.cvtColor(result_array, cv2.COLOR_BGR2RGB))
        plt.title(f"YOLOv11s (Small) Tahmini: {os.path.basename(img_path)}")
        plt.axis('off')
        plt.show() 

    print("🎉 Test Tamamlandı!")

if __name__ == '__main__':
    main()