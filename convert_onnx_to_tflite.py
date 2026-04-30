import os
import subprocess

def main():
    # 1. Dosya Yolları
    # Az önce oluşan ONNX dosyası (best.pt ile aynı klasörde oluşur)
    onnx_path = r"C:\YAM435_Proje\runs\detect\yolov11m_v1\weights\best.onnx"
    
    # Çıktıyı nereye koyalım?
    output_folder = r"C:\YAM435_Proje\runs\detect\yolov11m_v1\weights\tflite_cikti"

    if not os.path.exists(onnx_path):
        print("❌ HATA: 'best.onnx' dosyası yok. Önce 1. Aşamayı çalıştır!")
        return

    print("🤖 ONNX -> TFLite Dönüştürme Başlıyor...")

    # 2. Komutu Hazırla (onnx2tf aracı)
    command = [
        "onnx2tf",
        "-i", onnx_path,       # Girdi
        "-o", output_folder,   # Çıktı Klasörü
        "-nuo"                 # Gereksiz optimizasyonları atla
    ]

    # 3. Çalıştır
    try:
        subprocess.run(command, check=True)
        print("\n" + "="*40)
        print("🎉 TEBRİKLER! İŞLEM TAMAM!")
        print(f"📂 Dosyan burada: {output_folder}")
        print("➡️ Alacağın dosya: best_float32.tflite")
        print("="*40)
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Dönüştürme hatası: {e}")

if __name__ == '__main__':
    main()