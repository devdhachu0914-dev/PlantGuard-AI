
from flask import Flask, render_template, request, jsonify
import os
import uuid
import cv2
import numpy as np

from collections import Counter, deque
from predict import predict_disease, predict_frame

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# History for stable live detection
disease_history = deque(maxlen=8)
confidence_history = deque(maxlen=8)


@app.route("/")
def home():
    return render_template("index.html")


def process_prediction(file):

    if not file or file.filename == "":
        return "No image selected"

    filename = f"{uuid.uuid4().hex}.jpg"
    filepath = os.path.join(UPLOAD_FOLDER, filename)

    file.save(filepath)

    result = predict_disease(filepath)

    return render_template(
        "result.html",
        disease=result["disease"],
        confidence=result["confidence"],
        symptoms=result["symptoms"],
        cause=result["cause"],
        treatment=result["treatment"],
        prevention=result["prevention"]
    )


@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return "No image uploaded", 400

    return process_prediction(request.files["image"])


@app.route("/camera")
def camera():
    return render_template("camera.html")


@app.route("/camera_frame", methods=["POST"])
def camera_frame():

    if "frame" not in request.files:
        return jsonify({"error": "No camera frame received"}), 400

    file = request.files["frame"]

    image_bytes = np.frombuffer(file.read(), np.uint8)
    frame = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)

    if frame is None:
        return jsonify({"error": "Invalid camera frame"}), 400

    # Run the existing AI model
    disease, confidence, bbox = predict_frame(frame)

    disease_history.append(disease)
    confidence_history.append(confidence)

    most_common = Counter(disease_history).most_common(1)[0]

    stable_disease = most_common[0]
    count = most_common[1]

    if count >= 5 and stable_disease not in [
        "No leaf detected",
        "Please show leaf clearly"
    ]:

        display_disease = stable_disease

        valid_conf = [
            c for d, c in zip(disease_history, confidence_history)
            if d == stable_disease and c > 0
        ]

        display_confidence = (
            sum(valid_conf) / len(valid_conf)
            if valid_conf else 0.0
        )

        status = "green"

    else:

        display_disease = stable_disease
        display_confidence = 0.0
        status = "red"

    return jsonify({
        "disease": display_disease,
        "confidence": round(display_confidence, 2),
        "status": status,
        "bbox": list(bbox)
    })


if __name__ == "__main__":
    app.run(debug=True)
