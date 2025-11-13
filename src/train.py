# src/train.py
"""
Training script.

Usage:
python -m src.train --csv PATH --images_dir PATH --out_dir ./models
"""
import os
import json
import argparse
import joblib
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.metrics import r2_score

from src.data_prep import load_and_clean, prepare_address_encoding, split_and_compute_scalers, save_metadata
from src.model import build_model
from src.mlflow_utils import init_mlflow, log_run_artifacts

import tensorflow as tf

AUTOTUNE = tf.data.AUTOTUNE

def preprocess_image(path, img_size=(224,224)):
    img = tf.io.read_file(path)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, img_size)
    img = tf.keras.applications.mobilenet_v2.preprocess_input(img)
    return img

def make_dataset(df_local, numeric_cols, numeric_means, numeric_stds, target_scaler, batch_size=16, shuffle=True, augment=False):
    image_paths = df_local['image_path'].values
    numeric_values = df_local[numeric_cols].values.astype('float32')
    addr_idxs = df_local['addr_idx'].values.astype('int32')
    targets_log = df_local['target_log'].values.astype('float32')
    targets_scaled = target_scaler.transform(targets_log.reshape(-1,1)).astype('float32')

    ds = tf.data.Dataset.from_tensor_slices((image_paths, numeric_values, addr_idxs, targets_scaled))

    def _map(path, numeric, addr, target_scaled):
        img = preprocess_image(path)
        if augment:
            img = tf.image.random_flip_left_right(img)
            img = tf.image.random_brightness(img, 0.08)
            img = tf.image.random_contrast(img, 0.08, 0.15)
        numeric_scaled = (numeric - numeric_means.values) / numeric_stds.values
        return {"image_input": img, "numeric_input": numeric_scaled, "addr_input": addr}, target_scaled

    if shuffle:
        ds = ds.shuffle(buffer_size=2048, seed=42)
    ds = ds.map(_map, num_parallel_calls=AUTOTUNE).batch(batch_size).prefetch(AUTOTUNE)
    return ds

def plot_history(history, out_path):
    plt.figure(figsize=(12,4))
    plt.subplot(1,2,1)
    plt.plot(history.history['mae'], label='Train MAE')
    plt.plot(history.history['val_mae'], label='Val MAE')
    plt.xlabel('Epoch'); plt.ylabel('MAE (Scaled Log)'); plt.legend(); plt.title('MAE')
    plt.subplot(1,2,2)
    plt.plot(history.history['rmse'], label='Train RMSE')
    plt.plot(history.history['val_rmse'], label='Val RMSE')
    plt.xlabel('Epoch'); plt.ylabel('RMSE (Scaled Log)'); plt.legend(); plt.title('RMSE')
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def main(args):
    os.makedirs(args.out_dir, exist_ok=True)
    df, numeric_cols, img_col = load_and_clean(args.csv, args.images_dir)
    df, addr_to_idx = prepare_address_encoding(df, top_n=args.top_addrs)
    train_df, val_df, numeric_means, numeric_stds, target_scaler = split_and_compute_scalers(df, numeric_cols, test_size=args.val_fraction, random_state=args.random_state)
    save_metadata(args.out_dir, numeric_cols, numeric_means, numeric_stds, addr_to_idx)
    joblib.dump(target_scaler, os.path.join(args.out_dir, "target_scaler.pkl"))

    train_ds = make_dataset(train_df, numeric_cols, numeric_means, numeric_stds, target_scaler, batch_size=args.batch_size, shuffle=True, augment=True)
    val_ds = make_dataset(val_df, numeric_cols, numeric_means, numeric_stds, target_scaler, batch_size=args.batch_size, shuffle=False, augment=False)

    model = build_model(img_size=(args.img_size, args.img_size, 3),
                        num_numeric=len(numeric_cols),
                        num_addr=len(addr_to_idx),
                        freeze_base=True,
                        lr=args.lr)

    model.summary()

    callbacks = [
        EarlyStopping(monitor='val_mae', patience=6, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_mae', factor=0.5, patience=3, min_lr=1e-7),
        ModelCheckpoint(os.path.join(args.out_dir, "hybrid_house_best.h5"), monitor='val_mae', save_best_only=True)
    ]

    init_mlflow(args.mlflow_experiment)

    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)

    # evaluate
    eval_res = model.evaluate(val_ds, return_dict=True)
    print("Eval (scaled log target):", eval_res)

    # predictions and inverse transforms
    y_pred_scaled = model.predict(val_ds)
    y_true_scaled = np.concatenate([y for x,y in val_ds], axis=0).reshape(-1,1)

    y_pred_log = target_scaler.inverse_transform(y_pred_scaled).flatten()
    y_true_log = target_scaler.inverse_transform(y_true_scaled).flatten()

    y_pred_real = np.expm1(y_pred_log)
    y_true_real = np.expm1(y_true_log)

    mae_real = np.mean(np.abs(y_true_real - y_pred_real))
    rmse_real = np.sqrt(np.mean((y_true_real - y_pred_real)**2))
    r2 = r2_score(y_true_real, y_pred_real)

    final_metrics = {
        "real_mae": float(mae_real),
        "real_rmse": float(rmse_real),
        "r2": float(r2),
        "eval_scaled_mae": float(eval_res.get('mae', 0)),
        "eval_scaled_rmse": float(eval_res.get('rmse', 0))
    }

    print("Final real-scale metrics:", final_metrics)

    # save artifacts
    model.save(os.path.join(args.out_dir, "hybrid_house_full_model"))
    joblib.dump(target_scaler, os.path.join(args.out_dir, "target_scaler.pkl"))
    with open(os.path.join(args.out_dir, "final_metrics.json"), "w") as f:
        json.dump(final_metrics, f)

    plot_history(history, os.path.join(args.out_dir, "training_history.png"))

    # log to mlflow
    params = {"batch_size": args.batch_size, "lr": args.lr, "img_size": args.img_size, "epochs": args.epochs}
    init_mlflow(args.mlflow_experiment)
    log_run_artifacts(run_name=args.run_name, model=model, metadata_paths=[os.path.join(args.out_dir, "metadata.json"),
                                                                           os.path.join(args.out_dir, "target_scaler.pkl"),
                                                                           os.path.join(args.out_dir, "training_history.png")],
                      params=params, metrics=final_metrics)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--images_dir", required=True)
    parser.add_argument("--out_dir", default="./models")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--val_fraction", type=float, default=0.15)
    parser.add_argument("--top_addrs", type=int, default=200)
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--mlflow_experiment", type=str, default="hybrid_house_price")
    parser.add_argument("--run_name", type=str, default="run1")
    args = parser.parse_args()
    main(args)
