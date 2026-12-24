import torch
import pandas as pd
import joblib
import json
from pathlib import Path

model_path = Path("models/lstm")

checkpoint = torch.load(
    model_path / "lstm.pth",
    map_location="cpu",
    weights_only=True
)

print("Model checkpoint loaded successfully.")
print("Best epoch:", checkpoint["best_epoch"])
print("Threshold:", checkpoint["threshold"])

parameters = sum(
    value.numel()
    for value in checkpoint["model_state_dict"].values()
)

print("Saved parameters:", parameters)

scaler = joblib.load(model_path / "scaler.joblib")
print("Scaler loaded successfully.")

with open(model_path / "metadata.json") as file:
    metadata = json.load(file)

print("Metadata loaded successfully.")

predictions = pd.read_parquet(
    "results/lstm/validation_predictions.parquet"
)

print("Saved predictions:", len(predictions))
print(predictions.head())

assert parameters == 56129
assert len(predictions) == 203570
assert predictions["Score"].notna().all()

print("\nAll LSTM artifacts verified successfully!")