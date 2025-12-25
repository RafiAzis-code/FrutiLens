# train_model.py
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# Konfigurasi
IMG_WIDTH, IMG_HEIGHT = 150, 150
BATCH_SIZE = 32
EPOCHS = 30 
DATASET_DIR = './dataset/Training' 

# 10 Kelas Buah Target
CLASSES = ['apple', 'banana', 'avocado', 'cherry', 'kiwi', 
           'mango', 'orange', 'pineapple', 'strawberries', 'watermelon']

def create_model():
    model = Sequential([
        # Layer 1: Deteksi fitur dasar (tepi, garis)
        Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_WIDTH, IMG_HEIGHT, 3)),
        MaxPooling2D(2, 2),
        
        # Layer 2: Deteksi bentuk kompleks
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        
        # Layer 3: Deteksi tekstur spesifik
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        
        Flatten(),
        Dropout(0.5), # Mencegah overfitting
        Dense(512, activation='relu'),
        Dense(len(CLASSES), activation='softmax') # Output layer
    ])
    
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

if __name__ == "__main__":
    # Augmentasi Data (Agar model lebih pintar mengenali variasi gambar)
    train_datagen = ImageDataGenerator(rescale=1./255, rotation_range=20, horizontal_flip=True)
    
    # Load Data
    train_generator = train_datagen.flow_from_directory(
        DATASET_DIR,
        target_size=(IMG_WIDTH, IMG_HEIGHT),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        classes=CLASSES
    )

    model = create_model()
    print("Mulai Training...")
    model.fit(train_generator, epochs=EPOCHS)
    
    # Simpan Model
    if not os.path.exists('model'):
        os.makedirs('model')
    model.save('model/fruit_model.h5')
    print("Model berhasil disimpan di folder 'model/'")