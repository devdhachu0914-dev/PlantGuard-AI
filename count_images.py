import os

classes = [
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Tomato_healthy"
]

for cls in classes:
    count = len(os.listdir(os.path.join("dataset", cls)))
    print(cls, ":", count)
    