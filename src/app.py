# src/app.py
import os
import json
import joblib
import numpy as np
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from tensorflow import keras
from PIL import Image
import io
import uvicorn
from src.data_prep import load_metadata

app = FastAPI(title="Hybrid House Price API")

MODEL_DIR = os.environ.get("MODEL_DIR", "models/hybrid_house_best.h5")
METADATA = os.environ.get("METADATA_PATH", "models/metadata.json")
SCALER = os.environ.get("TARGET_SCALER", "models/target_scaler.pkl")

# load on startup
model = None
meta = None
target_scaler = None

@app.on_event("startup")
def load_artifacts():
    global model, meta, target_scaler
    meta = load_metadata(METADATA)
    model = keras.models.load_model(MODEL_DIR,compile=False)
    target_scaler = joblib.load(SCALER)

class PredictRequest(BaseModel):
    numeric: dict
    address: str

def preprocess_pil(img_pil, img_size=224):
    img = img_pil.resize((img_size, img_size))
    arr = np.array(img).astype('float32')
    arr = keras.applications.mobilenet_v2.preprocess_input(arr)
    return arr

@app.post("/predict")
async def predict_file(request: PredictRequest, file: UploadFile = File(...)):
    # read image
    img_bytes = await file.read()
    img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
    img_arr = preprocess_pil(img, img_size=224)

    numeric_cols = meta['numeric_cols']
    means = np.array([meta['means'][c] for c in numeric_cols], dtype='float32')
    stds = np.array([meta['stds'][c] for c in numeric_cols], dtype='float32')
    numeric_vals = np.array([float(request.numeric.get(c, 0)) for c in numeric_cols], dtype='float32')
    numeric_scaled = (numeric_vals - means) / stds
    addr_to_idx = meta['addr_to_idx']
    addr_idx = addr_to_idx.get(request.address, addr_to_idx.get('OTHER_LOCATION', 0))

    X = {
        "image_input": np.expand_dims(img_arr, axis=0),
        "numeric_input": np.expand_dims(numeric_scaled, axis=0),
        "addr_input": np.array([addr_idx])
    }
    pred_scaled = model.predict(X)
    pred_log = target_scaler.inverse_transform(pred_scaled).flatten()[0]
    pred_price = float(np.expm1(pred_log))
    return {"predicted_price": pred_price}

@app.get("/health")
def health():
    return {"status": "ok"}

# for local dev
if __name__ == "__main__":
    uvicorn.run("src.app:app", host="0.0.0.0", port=8000, reload=True)
