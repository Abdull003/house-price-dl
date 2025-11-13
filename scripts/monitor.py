# scripts/monitor.py
"""
Basic monitoring script - compare new predictions CSV to baseline metrics.
Assumes you have a CSV with columns: actual_price, predicted_price, timestamp
"""
import pandas as pd
import numpy as np
import argparse
import json
from sklearn.metrics import mean_absolute_error, mean_squared_error

def summary_metrics(df):
    mae = mean_absolute_error(df['actual_price'], df['predicted_price'])
    rmse = mean_squared_error(df['actual_price'], df['predicted_price'], squared=False)
    return {"mae": mae, "rmse": rmse, "count": len(df)}

def main(args):
    baseline = pd.read_csv(args.baseline_csv)
    new = pd.read_csv(args.new_csv)
    b = summary_metrics(baseline)
    n = summary_metrics(new)
    print("Baseline:", b)
    print("New:", n)
    # simple drift detection
    drift = (n['mae'] - b['mae']) / (b['mae'] + 1e-9)
    print(f"Relative MAE change: {drift*100:.2f}%")
    if drift > 0.2:
        print("ALERT: MAE increased by >20% compared to baseline.")
    else:
        print("No major drift detected.")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--baseline_csv", required=True)
    p.add_argument("--new_csv", required=True)
    args = p.parse_args()
    main(args)
