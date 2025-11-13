# src/data_prep.py
import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_and_clean(csv_path, images_dir, img_col_candidates=None):
    """
    Load CSV, find image filename column, clean price and numeric cols,
    remove extreme price outliers (IQR), and filter missing images.
    Returns full dataframe.
    """
    img_col_candidates = img_col_candidates or ['image_filename','image','filename','image_name','img']
    df = pd.read_csv(csv_path)
    img_col = next((c for c in img_col_candidates if c in df.columns), None)
    if img_col is None:
        raise ValueError("Couldn't find image filename column in CSV.")
    if 'price' not in df.columns:
        raise ValueError("CSV must contain 'price' column.")
    # clean price
    df['price'] = pd.to_numeric(df['price'].astype(str).str.replace(',', '').str.strip(), errors='coerce')
    df = df[df['price'] > 0].copy()
    # remove outliers by IQR
    q1 = df['price'].quantile(0.25)
    q3 = df['price'].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    df = df[(df['price'] >= lower) & (df['price'] <= upper)].reset_index(drop=True)
    # numeric columns
    numeric_cols = [c for c in ['house_size','land_size','bedrooms','bathrooms'] if c in df.columns]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        df[col] = df[col].fillna(df[col].median())
    # Address
    if 'Address' not in df.columns:
        raise ValueError("CSV must contain 'Address' column.")
    # image path
    df['image_path'] = df[img_col].apply(lambda f: os.path.join(images_dir, str(f)))
    df = df[df['image_path'].apply(os.path.exists)].reset_index(drop=True)
    # log target
    df['target_log'] = np.log1p(df['price'])
    return df, numeric_cols, img_col

def prepare_address_encoding(df, top_n=200):
    """
    Limit Address values to top N and map to indexes.
    Returns df with 'Address_clean' and 'addr_idx', and addr_to_idx dict.
    """
    top_addrs = df['Address'].value_counts().index[:top_n].tolist()
    df['Address_clean'] = df['Address'].where(df['Address'].isin(top_addrs), 'OTHER_LOCATION')
    addr_to_idx = {addr: idx for idx, addr in enumerate(sorted(df['Address_clean'].unique()))}
    df['addr_idx'] = df['Address_clean'].map(addr_to_idx)
    return df, addr_to_idx

def split_and_compute_scalers(df, numeric_cols, test_size=0.15, random_state=42):
    train_df, val_df = train_test_split(df, test_size=test_size, random_state=random_state)
    numeric_means = train_df[numeric_cols].mean()
    numeric_stds = train_df[numeric_cols].std().replace(0, 1.0)
    target_scaler = StandardScaler()
    target_scaler.fit(train_df['target_log'].values.reshape(-1,1))
    return train_df, val_df, numeric_means, numeric_stds, target_scaler

def save_metadata(out_dir, numeric_cols, numeric_means, numeric_stds, addr_to_idx):
    os.makedirs(out_dir, exist_ok=True)
    meta = {
        "numeric_cols": numeric_cols,
        "means": numeric_means.to_dict(),
        "stds": numeric_stds.to_dict(),
        "addr_to_idx": addr_to_idx
    }
    with open(os.path.join(out_dir, "metadata.json"), "w") as f:
        json.dump(meta, f)
    return os.path.join(out_dir, "metadata.json")

def load_metadata(meta_path):
    with open(meta_path, "r") as f:
        return json.load(f)
