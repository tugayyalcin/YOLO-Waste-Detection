import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from ultralytics import YOLO
import torch
import os

# --- AYARLAR ---
# Eğittiğimiz tüm modellerin 'best.pt' dosya yolları.
# Eğer klasör ismin farklıysa buradan düzeltmelisin!
models_dict = {
    "YOLOv11m": r"runs/detect/yolov11m_v1/weights/best.pt",
    "YOLOv11s": r"runs/detect/yolov11s_upgrade/weights/best.pt",
    "YOLOv11n": r"runs/detect/yolov11n_v1/weights/best.pt",
    "YOLOv10n": r"runs/detect/yolov10n_nms_free/weights/best.pt",
    "YOLOv8n": r"runs/detect/yolov8n_rakip/weights/best.pt",
    "YOLOv5nu": r"runs/detect/yolov5nu_klasik/weights/best.pt"
}   
DATA_PATH = r"C:\YAM435_Proje\data.yaml"

def main():
    final_results = []

    print("🚀 BÜYÜK FİNAL: Tüm Modellerin Karşılaştırmalı Analizi Başlıyor...\n")

    for model_name, model_path in models_dict.items():
        # GPU Temizliği (Hafıza dolmasın)
        torch.cuda.empty_cache()

        # Model Dosyası Var mı Kontrolü
        if not os.path.exists(model_path):
            print(f"⚠️ HATA: {model_name} dosyası bulunamadı! ({model_path})")
            print("   -> Bu model atlanıyor.")
            continue

        print(f"🔄 Analiz Ediliyor: {model_name}...")
        
        try:
            # Modeli Yükle
            model = YOLO(model_path)
            
            # Validation (Test Verisi Üzerinde)
            metrics = model.val(
                data=DATA_PATH,
                split='test',
                imgsz=512,
                batch=4, # 4GB VRAM için güvenli sınır
                verbose=False,
                plots=False
            )

            # --- METRİKLERİ ÇEK ---
            precision = metrics.box.mp   # Mean Precision
            recall = metrics.box.mr      # Mean Recall
            map50 = metrics.box.map50    # mAP@50 (Genel Başarı/Accuracy yerine geçer)
            
            # F1 Score Hesaplama: F1 = 2 * (P * R) / (P + R)
            # (Sıfıra bölünme hatasını önlemek için +1e-16 ekliyoruz)
            f1_score = 2 * (precision * recall) / (precision + recall + 1e-16)

            # Hız (Inference Time) - ms cinsinden
            # metrics.speed sözlüğünden 'inference' değerini alıyoruz
            speed = metrics.speed['inference']

            # Listeye Ekle
            final_results.append({
                "Model": model_name,
                "mAP50 (Başarı)": round(map50 * 100, 2),
                "Precision (Keskinlik)": round(precision * 100, 2),
                "Recall (Yakalama)": round(recall * 100, 2),
                "F1 Score": round(f1_score * 100, 2),
                "Hız (ms)": round(speed, 2)
            })
            
            print(f"   ✅ Tamamlandı. mAP: %{map50*100:.2f}")

        except Exception as e:
            print(f"   ❌ Hata oluştu: {e}")

    # --- SONUÇLARI GÖSTER VE KAYDET ---
    if not final_results:
        print("\n❌ Hiçbir model analiz edilemedi. Dosya yollarını kontrol et!")
        return

    # DataFrame Oluştur
    df = pd.DataFrame(final_results)
    
    # Konsola Şık Bir Tablo Bas
    print("\n" + "="*80)
    print("🏆 NİHAİ KARŞILAŞTIRMA TABLOSU")
    print("="*80)
    print(df.to_string(index=False))
    print("="*80)

    # Excel Olarak Kaydet (Rapor için)
    df.to_excel("Proje_Model_Karsilastirma.xlsx", index=False)
    print("\n📄 Veriler 'Proje_Model_Karsilastirma.xlsx' dosyasına kaydedildi.")

    # --- GRAFİK ÇİZ ---
    plot_metrics(df)

def plot_metrics(df):
    # Grafik Ayarları
    plt.figure(figsize=(14, 6))
    
    # Veriyi grafik için erit (melt) - Pandas işlemi
    df_melted = df.melt(id_vars=["Model"], 
                        value_vars=["mAP50 (Başarı)", "Precision (Keskinlik)", "Recall (Yakalama)", "F1 Score"],
                        var_name="Metrik", value_name="Skor (%)")

    # Çubuk Grafik
    sns.set_style("whitegrid")
    chart = sns.barplot(x="Model", y="Skor (%)", hue="Metrik", data=df_melted, palette="viridis")
    
    plt.title("Yapay Zeka Modellerinin Performans Karşılaştırması", fontsize=16)
    plt.ylabel("Skor (%)", fontsize=12)
    plt.xlabel("Modeller", fontsize=12)
    plt.ylim(60, 100) # Grafiği 60-100 arasına odaklar
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # Değerleri çubukların üzerine yaz
    for container in chart.containers:
        chart.bar_label(container, fmt='%.1f')

    plt.tight_layout()
    plt.show()
    print("📊 Grafik ekrana basıldı.")

if __name__ == '__main__':
    # Pandas ve Seaborn yoksa kur uyarısı
    try:
        import seaborn
        import openpyxl 
    except ImportError:
        print("⚠️ Eksik kütüphane! Lütfen şunu çalıştır: pip install pandas seaborn openpyxl")
    
    main()