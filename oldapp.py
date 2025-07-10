# # # from flask import Flask, render_template, request
# # # import joblib
# # # from PIL import Image
# # # import numpy as np
# # # import os
# # # from werkzeug.utils import secure_filename

# # # app = Flask(__name__)
# # # app.config['UPLOAD_FOLDER'] = 'uploads'  # Create this folder
# # # ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

# # # # Ensure the upload folder exists
# # # if not os.path.exists(app.config['UPLOAD_FOLDER']):
# # #     os.makedirs(app.config['UPLOAD_FOLDER'])

# # # # Load your machine learning model
# # # try:
# # #     model = joblib.load('mymodel.pkl')
# # # except Exception as e:
# # #     print(f"Error loading the model: {e}")
# # #     model = None  # Handle the case where the model fails to load

# # # def allowed_file(filename):
# # #     return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# # # def preprocess_image(image_path):
# # #     # # Load and preprocess the test image
# # #     # img = Image.open(image_path).resize((150, 150))  # Resize to match VGG16 input size
# # #     # img_array = Image.img_to_array(img)  # Convert image to numpy array
# # #     # img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
# # #     # img_array = img_array / 255.0 
# # #     try:
# # #         img = Image.open(image_path).resize((150, 150)) # Example resizing
# # #         img_array = np.array(img) / 255.0 # Example normalization
# # #         img_array = np.expand_dims(img_array, axis=0) # Add batch dimension
# # #         return img_array
# # #     except Exception as e:
# # #         print(f"Error preprocessing image: {e}")
# # #         return None

# # # @app.route('/', methods=['GET'])
# # # def index():
# # #     return render_template('index.html')

# # # @app.route('/predict', methods=['POST'])
# # # def predict():
# # #     if request.method == 'POST':
# # #         # Check if a file was uploaded
# # #         if 'image' not in request.files:
# # #             return render_template('index.html', error='No file part')

# # #         file = request.files['image']

# # #         if file.filename == '':
# # #             return render_template('index.html', error='No selected file')

# # #         if file and allowed_file(file.filename):
# # #             filename = secure_filename(file.filename)
# # #             filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
# # #             file.save(filepath)

# # #             # Preprocess the image
# # #             processed_image = preprocess_image(filepath)

# # #             if processed_image is not None and model is not None:
# # #                 # Make prediction
# # #                 prediction = model.predict(processed_image)

          
# # #                 result = f"Prediction: {prediction}" # Placeholder

# # #                 # Remove the uploaded file
# # #                 os.remove(filepath)

# # #                 return render_template('index.html', result=result, uploaded_image=filename)
# # #             else:
# # #                 return render_template('index.html', error='Error during image processing or model loading.')
# # #         else:
# # #             return render_template('index.html', error='Invalid file type. Allowed types are png, jpg, jpeg.')

# # #     return render_template('index.html')

# # # if __name__ == '__main__':
# # #     app.run(debug=True)




# # from flask import Flask, render_template, request
# # from tensorflow import keras  # Import Keras for model loading
# # import os
# # from werkzeug.utils import secure_filename
# # from PIL import Image
# # import numpy as np

# # app = Flask(__name__)
# # app.config['UPLOAD_FOLDER'] = 'uploads'
# # ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

# # if not os.path.exists(app.config['UPLOAD_FOLDER']):
# #     os.makedirs(app.config['UPLOAD_FOLDER'])

# # # Load your Keras model
# # model = keras.models.load_model('my_model.h5')  # Assuming you saved it as 'my_model.h5'

# # def allowed_file(filename):
# #     return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# # def preprocess_image(image_path):
# #     try:
# #         img = Image.open(image_path).resize((224, 224))  # Resize to match your model input
# #         img_array = np.array(img) / 255.0  # Normalize
# #         img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
# #         return img_array
# #     except Exception as e:
# #         print(f"Error preprocessing image: {e}")
# #         return None

# # @app.route('/', methods=['GET'])
# # def index():
# #     return render_template('index.html')

# # @app.route('/predict', methods=['POST'])
# # def predict():
# #     if request.method == 'POST':
# #         if 'image' not in request.files:
# #             return render_template('index.html', error='No file part')

# #         file = request.files['image']

# #         if file.filename == '':
# #             return render_template('index.html', error='No selected file')

# #         if file and allowed_file(file.filename):
# #             filename = secure_filename(file.filename)
# #             filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
# #             file.save(filepath)

# #             processed_image = preprocess_image(filepath)

# #             if processed_image is not None:
# #                 prediction = model.predict(processed_image) 
# #                 # Interpret the prediction (e.g., if prediction[0][0] > 0.5: result = "Tumor detected" else: result = "No tumor")
# #                 result = f"Prediction: {prediction}"

# #                 os.remove(filepath)

# #                 return render_template('index.html', result=result, uploaded_image=filename)
# #             else:
# #                 return render_template('index.html', error='Error during image processing')
# #         else:
# #             return render_template('index.html', error='Invalid file type')

# #     return render_template('index.html')

# # if __name__ == '__main__':
# #     app.run(debug=True)

from flask import Flask, render_template, request
import torch
import torch.nn as nn
from torchvision import transforms
import numpy as np
import os
from werkzeug.utils import secure_filename
from PIL import Image

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

if not os.path.exists(app.config['UPLOAD_FOLDER']):
    os.makedirs(app.config['UPLOAD_FOLDER'])

# Define your CNN model architecture here
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.cnn_model = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=6, kernel_size=5),
            nn.Tanh(),
            nn.AvgPool2d(kernel_size=2, stride=5),
            nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5),
            nn.Tanh(),
            nn.AvgPool2d(kernel_size=2, stride=5)
        )

        self.fc_model = nn.Sequential(
            nn.Linear(in_features=256, out_features=120),
            nn.Tanh(),
            nn.Linear(in_features=120, out_features=84),
            nn.Tanh(),
            nn.Linear(in_features=84, out_features=1)
        )

    def forward(self, x):
        x = self.cnn_model(x)
        x = x.view(x.size(0), -1)
        x = self.fc_model(x)
        #x = F.sigmoid(x) # Sigmoid is applied later in the predict function
        return x

# Load your PyTorch model
device = torch.device('cpu')  # or 'cuda' if you have a GPU
model = CNN().to(device)
model.load_state_dict(torch.load('shreya.pkl', map_location=device , weights_only=False))
model.eval()  # Set the model to evaluation mode


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS



def preprocess_image(image_path):
    try:
        transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            # Add normalization if used during training
            # transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        image = Image.open(image_path).convert('RGB')
        image_tensor = transform(image).unsqueeze(0).to(device)
        return image_tensor
    except Exception as e:
        print(f"Error preprocessing image: {e}")
        return None

def threshold(x):
    return (x > 0.5).astype(int) # Example threshold function

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        if 'image' not in request.files:
            return render_template('index.html', error='No file part')

        file = request.files['image']

        if file.filename == '':
            return render_template('index.html', error='No selected file')

        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            processed_image = preprocess_image(filepath)

            if processed_image is not None:
                with torch.no_grad():
                    output = model(processed_image)
                    prediction_probability = torch.sigmoid(output).item() # Apply sigmoid here
                    predicted_class = 1 if prediction_probability > 0.5 else 0

                    if predicted_class == 1:
                        result = " NO Tumor detected"
                    else:
                        result = "tumor"

                    print("Raw Output:", output.item())
                    print("Prediction Probability:", prediction_probability)
                    print("Predicted Class:", predicted_class)

                    # output = model(processed_image.to(device))
                    # # prediction = torch.sigmoid(output)  # Apply sigmoid for binary classification
                    # print("Raw Output:", output)  # Print the raw output
                    # prediction = torch.sigmoid(output)
                    # print("Prediction (after sigmoid):", prediction.item())

                    # if prediction.item() >0.5 :
                    #     result = "Tumor detected"
                    # else:
                    #     result = "No tumor"

                    # if prediction[0] == 1:
                    #     result = "Tumor Detected"
                    # else:
                    #     result = "Healthy"

                os.remove(filepath)  # Remove the uploaded file after prediction

                return render_template('index.html', result=result, uploaded_image=filename)
            else:
                return render_template('index.html', error='Error during image processing')
        else:
            return render_template('index.html', error='Invalid file type')

    return render_template('index.html')


if __name__ == '__main__':
    app.run(debug=True)


