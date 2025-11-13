# tests/test_basic.py
import os
from src.data_prep import load_and_clean, prepare_address_encoding
import pandas as pd
import tempfile

def test_load_and_prepare():
    # create a tiny sample CSV
    tmp = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
    df = pd.DataFrame({
        "Address": ["A","B","A"],
        "price": [100000, 150000, 200000],
        "image": ["a.jpg","b.jpg","c.jpg"],
        "house_size": [100, 150, 120]
    })
    df.to_csv(tmp.name, index=False)
    # create dummy images dir and files
    images_dir = tempfile.mkdtemp()
    for fn in ["a.jpg","b.jpg","c.jpg"]:
        open(os.path.join(images_dir, fn),"wb").write(b"\x00\x00")
    df_loaded, numeric_cols, _ = load_and_clean(tmp.name, images_dir)
    df_encoded, addr_to_idx = prepare_address_encoding(df_loaded, top_n=10)
    assert 'addr_idx' in df_encoded.columns
