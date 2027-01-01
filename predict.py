import numpy as np
import cv2
import tensorflow as tf

tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

from disease_info import disease_info

model = load_model("model/plant_disease_model.keras")

class_names = [
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Tomato_healthy"
]

display_names = {
    "Potato___Early_blight": "Early Blight",
    "Potato___Late_blight": "Late Blight",
    "Tomato_healthy": "Healthy"
}

CONFIDENCE_THRESHOLD = 75.0


def is_plant_leaf(roi):
    """
    Checks if the targeted box contains actual plant leaf material.
    Filters out human skin, shirts, walls, and furniture backgrounds.
    """
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # Broad foliage hue range requiring real color saturation (S > 35)
    lower_plant = np.array([20, 35, 30])
    upper_plant = np.array([85, 255, 255])

    mask = cv2.inRange(hsv, lower_plant, upper_plant)
    plant_pixels = cv2.countNonZero(mask)
    total_pixels = roi.shape[0] * roi.shape[1]

    plant_ratio = (plant_pixels / total_pixels) * 100
    return plant_ratio > 8.0  # Requires at least 8% plant matter inside the focus box


def predict_frame(frame):
    h, w, _ = frame.shape
    cy, cx = h // 2, w // 2
    box_size = min(h, w) // 3  # Center focus area

    ymin, ymax = max(0, cy - box_size), min(h, cy + box_size)
    xmin, xmax = max(0, cx - box_size), min(w, cx + box_size)

    roi = frame[ymin:ymax, xmin:xmax]
    bbox = (xmin, ymin, xmax, ymax)

    # 1. Block prediction if ROI does not contain plant material
    if not is_plant_leaf(roi):
        return "No leaf detected", 0.0, bbox

    # 2. Convert BGR to RGB and process with Keras model
    rgb_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    img = cv2.resize(rgb_roi, (224, 224))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img, verbose=0)[0]
    top_idx = np.argmax(prediction)
    confidence = float(prediction[top_idx]) * 100

    if confidence < CONFIDENCE_THRESHOLD:
        return "Please show leaf clearly", 0.0, bbox

    actual_disease = class_names[top_idx]
    return display_names[actual_disease], round(confidence, 2), bbox


def predict_disease(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array, verbose=0)[0]
    top_idx = np.argmax(prediction)
    confidence = float(prediction[top_idx]) * 100

    if confidence < CONFIDENCE_THRESHOLD:
        return {
            "disease": "No leaf detected",
            "confidence": round(confidence, 2),
            "symptoms": "Please show a clear plant leaf.",
            "cause": "Low prediction confidence.",
            "treatment": "Hold leaf closer to camera.",
            "prevention": "Ensure good lighting."
        }

    actual_disease = class_names[top_idx]
    info = disease_info[actual_disease]

    return {
        "disease": display_names[actual_disease],
        "confidence": round(confidence, 2),
        "symptoms": info["symptoms"],
        "cause": info["cause"],
        "treatment": info["treatment"],
        "prevention": info["prevention"]
    }
