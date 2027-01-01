
import tensorflow as tf

# Load the existing trained model
model = tf.keras.models.load_model(
    "model/plant_disease_model.keras"
)

# Convert to TensorFlow Lite
converter = tf.lite.TFLiteConverter.from_keras_model(model)

# Optimise model size and inference
converter.optimizations = [tf.lite.Optimize.DEFAULT]

tflite_model = converter.convert()

# Save converted model
with open("model/plant_disease_model.tflite", "wb") as f:
    f.write(tflite_model)

print("TensorFlow Lite conversion completed!")
