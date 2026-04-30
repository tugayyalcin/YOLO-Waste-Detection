from ultralytics import YOLO
import torch
import multiprocessing

def main():
    # 1. GPU KONTROLÜ
    if torch.cuda.is_available():
        print(f"✅ GPU: {torch.cuda.get_device_name(0)}")
        # RTX 3050 VRAM temizliği
        torch.cuda.empty_cache()
    else:
        print("❌ GPU Yok! İşlemci kullanılacak.")

    # 2. MODEL YÜKLEME
    # Sıfırdan 100 epoch başlatıyoruz
    print("🔄 YOLOv11m (Medium) Yükleniyor...")
    model = YOLO("yolo11m.pt") 

    # 3. EĞİTİMİ BAŞLAT (100 EPOCH)
    print("🚀 100 Epochluk Büyük Eğitim Başlıyor...")
    
    model.train(
        data="data.yaml",   
        epochs=100,         # HEDEFİMİZ BU!
        imgsz=512,          
        
        # --- RTX 3050 AYARLARI ---
        batch=6,            # VRAM dolarsa bunu 4 yap
        device=0,           
        workers=4,          
        
        # --- EMNİYET SİBOBU ---
        patience=15,        # Eğer 15 epoch boyunca gelişmezse otomatik dur.
        
        name="yolov11m_100e", # Yeni klasör adı (eskisiyle karışmasın)
        exist_ok=True,      
        amp=True,
        
        # Ekstra İyileştirmeler (Medium için)
        optimizer='auto',   # Otomatik en iyi optimizasyoncuyu seçer
        cos_lr=True         # Öğrenme hızını dalgalı yapar (Daha iyi sonuç verir)
    )

    print("🎉 Eğitim Tamamlandı!")
    print(f"En iyi model: runs/detect/yolov11m_100e/weights/best.pt")

if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()