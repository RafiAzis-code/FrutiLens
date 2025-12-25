import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os

# --- KONFIGURASI ---
MODEL_PATH = 'model/fruit_model.h5'
TEST_DIR = './dataset/Test'
RESULT_DIR = 'eval_results'
IMG_WIDTH, IMG_HEIGHT = 150, 150
BATCH_SIZE = 32
CLASSES = ['apple', 'banana', 'avocado', 'cherry', 'kiwi', 
           'mango', 'orange', 'pineapple', 'strawberries', 'watermelon']

def generate_visuals():
    if not os.path.exists(RESULT_DIR): os.makedirs(RESULT_DIR)

    # 1. Load Data & Model
    print("⏳ Memuat Model & Data Testing...")
    try:
        model = load_model(MODEL_PATH)
    except:
        print("❌ Model tidak ditemukan!"); return

    test_datagen = ImageDataGenerator(rescale=1./255)
    test_generator = test_datagen.flow_from_directory(
        TEST_DIR, target_size=(IMG_WIDTH, IMG_HEIGHT), batch_size=BATCH_SIZE,
        class_mode='categorical', shuffle=False, classes=CLASSES
    )

    # 2. Prediksi
    predictions = model.predict(test_generator, steps=len(test_generator))
    y_pred = np.argmax(predictions, axis=1)
    y_true = test_generator.classes

    # --- GAMBAR 1: CONFUSION MATRIX
    print("📊 Membuat Confusion Matrix...")
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title('Confusion Matrix - Hasil Prediksi')
    plt.ylabel('Kenyataan (Data Asli)')
    plt.xlabel('Prediksi Model')
    plt.savefig(os.path.join(RESULT_DIR, 'confusion_matrix.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # --- GAMBAR 2: CLASSIFICATION REPORT
    print("📊 Membuat Tabel Laporan...")
    report_dict = classification_report(y_true, y_pred, target_names=CLASSES, 
                                        labels=np.arange(len(CLASSES)), output_dict=True)
    df = pd.DataFrame(report_dict).transpose()
    df = df.drop(['accuracy', 'macro avg', 'weighted avg']) # Kita ambil detail per kelas saja
    df = df.drop(columns=['support']) # Hapus support agar tabel lebih bersih
    
    plt.figure(figsize=(8, 6))
    # Menggunakan Blues agar beda warna dengan Confusion Matrix
    sns.heatmap(df, annot=True, cmap='Blues', fmt='.2f', vmin=0.0, vmax=1.0)
    plt.title('Tabel Performa (Precision, Recall, F1-Score)')
    plt.savefig(os.path.join(RESULT_DIR, 'tabel_classification_report.png'), dpi=300, bbox_inches='tight')
    plt.close()

    print(f"\n✅ SUKSES! Semua gambar untuk Bab 4 ada di folder '{RESULT_DIR}'")

if __name__ == "__main__":
    generate_visuals()