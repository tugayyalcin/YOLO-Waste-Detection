import torch
from ultralytics import checks

# 1. Genel YOLO/Sistem Kontrolü
print("--- Sistem Bilgisi ---")
checks()

# 2. GPU Kontrolü
print("\n--- GPU Durumu ---")
if torch.cuda.is_available():
    print(f"✅ GPU Algılandı: {torch.cuda.get_device_name(0)}")
    print(f"🧠 Toplam VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    print("🚀 Eğitime hazırsın!")
else:
    print("❌ GPU Algılanamadı! İşlemci (CPU) kullanılıyor. Bu çok yavaş olur.")
    print("Lütfen PyTorch'un CUDA versiyonunu kurduğundan emin ol.")