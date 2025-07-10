# from flask import Flask, request, jsonify, render_template
# import tensorflow as tf
# import cv2
# import numpy as np
# import os
# from werkzeug.utils import secure_filename
# import matplotlib.pyplot as plt
# import pickle

# app = Flask(__name__)

# # Load your model
# try:
#     model = tf.keras.models.load_model('shreya.h5')
# except OSError:
#     with open('shreya.pkl', 'rb') as file:
#         model = pickle.load(file)

# UPLOAD_FOLDER = 'uploads'
# ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

# app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
# os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# def allowed_file(filename):
#     return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# def preprocess_image(image_path):
#     img = cv2.imread(image_path)
#     img = cv2.resize(img, (224, 224))
#     img = img / 255.0
#     img = np.expand_dims(img, axis=0)
  
#     return img
    

# @app.route('/', methods=['GET', 'POST'])
# def upload_file():
#     if request.method == 'POST':
#         if 'file' not in request.files:
#             return jsonify({'error': 'No file part'})
#         file = request.files['file']
#         if file.filename == '':
#             return jsonify({'error': 'No selected file'})
#         if file and allowed_file(file.filename):
#             filename = secure_filename(file.filename)
#             filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
#             file.save(filepath)

#             image = preprocess_image(filepath)
#             prediction = model.predict(image)[0][0] #to get the float value.
#             result = "Tumor Detected" if prediction > 0.7 else "No Tumor Detected"

#             return render_template('result.html', prediction=prediction, result=result, image_path = filepath)
#         else:
#             return jsonify({'error': 'Invalid file type'})
#     return render_template('upload.html')

# if __name__ == '__main__':
#     app.run(debug=True)
from flask import Flask, request, render_template, jsonify
import tensorflow as tf
import cv2
import numpy as np
import os
from werkzeug.utils import secure_filename
import matplotlib.pyplot as plt
import io
import base64
from PIL import Image
from keras.applications.vgg16 import preprocess_input 
import pickle

app = Flask(__name__)

# Model Loading
try:
    model = tf.keras.models.load_model('shreya.h5')
except OSError:
    with open('shreya.pkl', 'rb') as file:
        model = pickle.load(file)

UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(image_path):
    img = cv2.imread(image_path)
    img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_CUBIC) 
    img = img / 255.0  # Min-max scaling to 0-1 range
    img = preprocess_input(img)  # VGG-16-specific preprocessing
    img = np.expand_dims(img, axis=0) 
    return img

@app.route('/', methods=['GET', 'POST'])
def upload_file():
    if request.method == 'POST':
        if 'file' not in request.files:
            return jsonify({'error': 'No file part'})
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No selected file'})
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            image = preprocess_image(filepath)
            prediction = model.predict(image)[0][0]
            if prediction > 1 - prediction:
                result = "Tumor Detected"
            else:
                result = "No Tumor Detected"
            # result = "Tumor Detected" if prediction > 0.73 else "No Tumor Detected"

            # Image display as base64
            img_display = cv2.imread(filepath)
            img_display = cv2.cvtColor(img_display, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(img_display)
            img_buffer = io.BytesIO()
            img_pil.save(img_buffer, format="JPEG")
            img_base64 = base64.b64encode(img_buffer.getvalue()).decode('utf-8')

            return render_template('result.html', prediction=prediction, result=result, image_base64=img_base64)
        else:
            return jsonify({'error': 'Invalid file type'})
    return render_template('upload.html')

if __name__ == '__main__':
    app.run(debug=True)