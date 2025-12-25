import matplotlib.pyplot as plt
import os

# --- DATA DARI LOG TERMINAL KAMU (Epoch 1-15) ---
epochs = range(1, 16)

# Data Akurasi (Accuracy)
acc = [
    0.2974, 0.4534, 0.5273, 0.5818, 0.6190, 
    0.6499, 0.6944, 0.7344, 0.7402, 0.7513, 
    0.7977, 0.7900, 0.8411, 0.8271, 0.8658
]

# Data Loss (Kerugian)
loss = [
    1.7828, 1.3999, 1.2316, 1.1188, 1.0267, 
    0.9441, 0.8457, 0.7475, 0.7138, 0.6754, 
    0.5832, 0.5669, 0.4337, 0.4835, 0.3795
]

# Buat Folder Simpan
RESULT_DIR = 'eval_results'
if not os.path.exists(RESULT_DIR):
    os.makedirs(RESULT_DIR)

# --- MEMBUAT GRAFIK STANDAR JURNAL ---
plt.figure(figsize=(12, 5))

# Subplot 1: Model Accuracy
plt.subplot(1, 2, 1)
plt.plot(epochs, acc, marker='o', label='Training Accuracy', color='green')
plt.title('Grafik Peningkatan Akurasi')
plt.xlabel('Epoch')
plt.ylabel('Akurasi (0-1)')
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()

# Subplot 2: Model Loss
plt.subplot(1, 2, 2)
plt.plot(epochs, loss, marker='o', label='Training Loss', color='red')
plt.title('Grafik Penurunan Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()

plt.tight_layout()

# Simpan Gambar
save_path = os.path.join(RESULT_DIR, 'grafik_training_loss_acc.png')
plt.savefig(save_path, dpi=300) # DPI 300 agar tajam saat di-print
print(f"✅ Gambar Grafik Training berhasil disimpan di: {save_path}")
plt.show()