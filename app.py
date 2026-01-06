import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
import numpy as np
from PIL import Image
import io

# -----------------------
# App setup
# -----------------------
app = FastAPI(title="Potato Disease Classifier API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------
# Load model
# -----------------------
MODEL_PATH = r"C:\Users\91906\OneDrive\Desktop\ethics project\potato_leaf_classifier.h5"
IMG_SIZE = 224

model = tf.keras.models.load_model(MODEL_PATH)

class_names = [
    "Potato___Early_Blight",
    "Potato___Late_Blight",
    "Potato___Healthy",
    "Not_Potato_Leaf"
]

# -----------------------
# Utils
# -----------------------
def prepare_image(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img = np.array(img, dtype=np.float32) / 255.0
    img = np.expand_dims(img, axis=0)
    return img

# -----------------------
# Routes
# -----------------------
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    img = prepare_image(image_bytes)

    preds = model.predict(img, verbose=0)
    idx = int(np.argmax(preds))
    confidence = float(np.max(preds)) * 100

    label = class_names[idx]

    if label == "Not_Potato_Leaf":
        return {
            "prediction": "Not a Potato Leaf",
            "confidence": confidence
        }

    return {
        "prediction": label.replace("Potato___", ""),
        "confidence": confidence
    }

@app.get("/")
def root():
    return {"status": "Potato Disease API running"}

# -----------------------
# 🚀 START SERVER (THIS FIXES EVERYTHING)
# -----------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
