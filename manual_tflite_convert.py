import os
import subprocess
import sys

def main():
    # 1. ORTAM DEĞİŞKENLERİ (Kritik Nokta!)
    # Bu ayarlar, TensorFlow'a "Yeni Keras'ı kullanma, eskisini kullan" der.
    os.environ["TF_USE_LEGACY_KERAS"] = "1"
    
    # 2. Dosya Yolları
    # Önceki denemeden kalan best.onnx dosyasını buluyoruz
    onnx_path = r"runs/detect/yolov11n_v1/weights/best.onnx"
    output_folder = r"runs/detect/yolov11n_v1/weights/tflite_model"

    if not os.path.exists(onnx_path):
        print("❌ HATA: 'best.onnx' dosyası bulunamadı!")
        print("Lütfen önceki export kodunun 'ONNX export success' dediğinden emin ol.")
        return

    print(f"🔄 Kaynak Dosya: {onnx_path}")
    print("🤖 Manuel Dönüştürme Başlıyor (ONNX -> TFLite)...")
    
    # 3. onnx2tf Komutunu Çalıştır
    # Bunu Python içinden terminal komutu olarak çağırıyoruz ki ortam değişkenleri işe yarasın.
    # -i: Input onnx
    # -o: Output folder
    # -v: Verbose (Detaylı log)
    command = [
        "onnx2tf",
        "-i", onnx_path,
        "-o", output_folder,
        "-nuo" # Gereksiz optimizasyonları atla (Hata riskini azaltır)
    ]

    try:
        subprocess.run(command, check=True)
        print("\n" + "="*40)
        print("🎉 TEBRİKLER! DÖNÜŞÜM BAŞARILI!")
        print(f"📂 TFLite dosyan şurada: {output_folder}")
        print("="*40)
        
    except subprocess.CalledProcessError as e:
        print("\n❌ HATA: Dönüştürme başarısız oldu.")
        print("Lütfen terminaldeki hata mesajını kontrol et.")

if __name__ == '__main__':
    main()