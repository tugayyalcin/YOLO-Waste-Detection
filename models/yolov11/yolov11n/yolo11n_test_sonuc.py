from ultralytics import YOLO
import cv2
import os
import matplotlib.pyplot as plt

def main():
    # 1. Eğittiğin Modeli Yükle
    # Eğitim bitince 'runs/detect/yolov11n_v1/weights/best.pt' dosyası oluşacak.
    # O dosyanın yolunu buraya veriyoruz.
    model_path = 'runs/detect/yolov11n_v1/weights/best.pt'
    
    if not os.path.exists(model_path):
        print("❌ HATA: Model dosyası bulunamadı!")
        print("Önce '3_egitim_nano.py' kodunu çalıştırıp eğitimi bitirmelisin.")
        return

    print(f"🧠 Eğitilmiş Model Yükleniyor: {model_path}")
    model = YOLO(model_path)

    # 2. Test Klasörünü Belirle
    # data.yaml'ın olduğu klasördeki 'test/images' yolunu bulalım
    # Genelde: C:\YAM435_Proje\test\images
    test_images_path = r"C:\YAM435_Proje\test\images" 

    if not os.path.exists(test_images_path):
        print("❌ Test klasörü bulunamadı. Lütfen yolu kontrol et.")
        return

    # 3. Tahmin Yap ve Göster
    print("🕵️ Tahminler yapılıyor...")
    
    # Klasörden rastgele 5 resim seçip test edelim
    images = [os.path.join(test_images_path, x) for x in os.listdir(test_images_path) if x.endswith(('.jpg', '.png'))][:5]

    for img_path in images:
        # Tahmin (conf=0.25 üzerini göster)
        results = model.predict(img_path, conf=0.25, imgsz=512)
        
        # Sonucu Görselleştir (Plot)
        result_array = results[0].plot() # Çizilmiş hali (numpy array)
        
        # Matplotlib ile Ekrana Bas (VS Code içinde pencere açar)
        plt.figure(figsize=(8, 6))
        plt.imshow(cv2.cvtColor(result_array, cv2.COLOR_BGR2RGB))
        plt.title(f"Tahmin: {os.path.basename(img_path)}")
        plt.axis('off')
        plt.show() # Pencereyi kapatınca sıradaki resme geçer

    print("🎉 Test Tamamlandı!")

if __name__ == '__main__':
    main()