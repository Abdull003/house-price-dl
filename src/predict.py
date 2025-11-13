# src/predict.py
"""
Simple CLI to load saved artifacts and predict on one example.
Usage:
python -m src.predict --model_dir ./models --image path/to/img.jpg --numeric "100,30,3,2" --address "Some Address"
Numeric order must match metadata numeric_cols in metadata.json
"""
import argparse
import json
import joblib
import numpy as np
from tensorflow import keras
from PIL import Image
import io
import tensorflow as tf
from src.data_prep import load_metadata

def preprocess_pil(img_pil, img_size=224):
    img = img_pil.resize((img_size, img_size))
    arr = np.array(img).astype('float32')
    arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
    return arr

def main(args):
    meta = load_metadata(args.metadata)
    model = keras.models.load_model(args.model_dir)
    target_scaler = joblib.load(args.target_scaler)
    numeric_cols = meta['numeric_cols']
    means = np.array([meta['means'][c] for c in numeric_cols], dtype='float32')
    stds = np.array([meta['stds'][c] for c in numeric_cols], dtype='float32')
    addr_to_idx = meta['addr_to_idx']

    numeric_vals = np.array([float(x) for x in args.numeric.split(',')], dtype='float32')
    numeric_scaled = (numeric_vals - means) / stds
    addr_idx = addr_to_idx.get(args.address, addr_to_idx.get('OTHER_LOCATION', 0))

    img = Image.open(args.image).convert('RGB')
    img_arr = preprocess_pil(img, img_size=args.img_size)

    X = {
        "image_input": np.expand_dims(img_arr, axis=0),
        "numeric_input": np.expand_dims(numeric_scaled, axis=0),
        "addr_input": np.array([addr_idx])
    }
    pred_scaled = model.predict(X)
    pred_log = target_scaler.inverse_transform(pred_scaled).flatten()[0]
    pred_price = np.expm1(pred_log)
    print(f"Predicted price: {pred_price:,.2f}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_dir", required=True)
    p.add_argument("--metadata", required=True)
    p.add_argument("--target_scaler", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--numeric", required=True)
    p.add_argument("--address", required=True)
    p.add_argument("--img_size", type=int, default=224)
    args = p.parse_args()
    main(args)
