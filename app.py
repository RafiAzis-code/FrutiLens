# app.py
from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from PIL import Image
import numpy as np
import os

app = Flask(__name__)

# Konfigurasi
MODEL_PATH = 'model/fruit_model.h5'
CLASSES = ['apple', 'banana', 'avocado', 'cherry', 'kiwi', 
           'mango', 'orange', 'pineapple', 'strawberries', 'watermelon']

# Database Informasi Buah (Rich Data)
FRUIT_INFO = {
    'apple': {'cal': '52 kcal', 'vit': 'Vitamin C, K', 'benefit': 'Meningkatkan kesehatan jantung & pencernaan.'},
    'banana': {'cal': '89 kcal', 'vit': 'Vitamin B6, C', 'benefit': 'Sumber energi instan & potasium tinggi.'},
    'avocado': {'cal': '160 kcal', 'vit': 'Vitamin K, E', 'benefit': 'Lemak sehat untuk otak & kulit.'},
    'cherry': {'cal': '50 kcal', 'vit': 'Vitamin C, A', 'benefit': 'Anti-inflamasi & meningkatkan kualitas tidur.'},
    'kiwi': {'cal': '61 kcal', 'vit': 'Vitamin C, K', 'benefit': 'Meningkatkan imun & kesehatan paru-paru.'},
    'mango': {'cal': '60 kcal', 'vit': 'Vitamin C, A', 'benefit': 'Mencegah anemia & menyehatkan mata.'},
    'orange': {'cal': '47 kcal', 'vit': 'Vitamin C', 'benefit': 'Antioksidan tinggi & menjaga tekanan darah.'},
    'pineapple': {'cal': '50 kcal', 'vit': 'Vitamin C, Manganese', 'benefit': 'Mempercepat penyembuhan & pencernaan.'},
    'strawberries': {'cal': '32 kcal', 'vit': 'Vitamin C, Manganese', 'benefit': 'Menjaga kesehatan jantung & gula darah.'},
    'watermelon': {'cal': '30 kcal', 'vit': 'Vitamin A, C', 'benefit': 'Menghidrasi tubuh & meredakan nyeri otot.'}
}

# Load Model (Global variable)
print("Loading AI Model...")
try:
    model = load_model(MODEL_PATH)
    print("Model Loaded Successfully!")
except:
    print("Model not found. Pastikan Anda sudah menjalankan train_model.py")
    model = None

def prepare_image(image, target_size):
    if image.mode != "RGB":
        image = image.convert("RGB")
    image = image.resize(target_size)
    image = img_to_array(image)
    image = np.expand_dims(image, axis=0)
    image = image / 255.0  # Normalisasi sama seperti saat training
    return image

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'})

    try:
        image = Image.open(file)
        processed_image = prepare_image(image, target_size=(150, 150))
        
        if model:
            prediction = model.predict(processed_image)
            index = np.argmax(prediction)
            confidence = float(np.max(prediction))
            fruit_name = CLASSES[index]
            
            # Ambil data detail
            info = FRUIT_INFO.get(fruit_name, {})
            
            return jsonify({
                'success': True,
                'fruit': fruit_name.capitalize(),
                'confidence': f"{confidence * 100:.2f}%",
                'calories': info.get('cal', '-'),
                'vitamins': info.get('vit', '-'),
                'benefits': info.get('benefit', '-')
            })
        else:
             return jsonify({'error': 'Model belum dimuat.'})

    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True)