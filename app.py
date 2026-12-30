from flask import Flask, render_template, request, Response
import os
from predict import predict_disease
from camera import generate_frames

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return "No image uploaded"

    file = request.files["image"]

    if file.filename == "":
        return "No file selected"

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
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


@app.route("/camera")
def camera():
    return render_template("camera.html")


@app.route("/video")
def video():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


if __name__ == "__main__":
    app.run(debug=True)