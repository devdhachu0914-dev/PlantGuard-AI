import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load trained model
model = load_model("model/plant_disease_model.keras")

# Class names
classes = [
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Tomato_healthy"
]

# Folder to test
folder = "dataset/Potato___Early_blight"

# Get the first image automatically
files = []

for file in os.listdir(folder):
    if file.lower().endswith((".jpg", ".jpeg", ".png")):
        files.append(file)

if len(files) == 0:
    print("No images found!")
    exit()

img_path = os.path.join(folder, files[0])

print("Testing Image:", img_path)

img = image.load_img(img_path, target_size=(128,128))
img = image.img_to_array(img)
img = np.expand_dims(img, axis=0)
img = img / 255.0

prediction = model.predict(img, verbose=0)

print("\nPrediction Values:", prediction)
print("Predicted Class:", classes[np.argmax(prediction)])
print("Confidence:", round(float(np.max(prediction))*100,2), "%")