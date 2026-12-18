"""Recheck the saved weights on CPU."""
import json
from pathlib import Path

import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from train import classifier

images, labels = load_digits(return_X_y=True)
_, x, _, y = train_test_split(
    images / 16, labels, test_size=0.2, random_state=42, stratify=labels
)
model = classifier()
model.load_state_dict(torch.load("digits.pt", map_location="cpu", weights_only=True))
with torch.no_grad():
    predictions = model.eval()(torch.tensor(x, dtype=torch.float32)).argmax(1)
correct = int((predictions.numpy() == y).sum())
print(f"{correct}/{len(y)} correct ({correct / len(y):.2%})")
metrics = json.loads(Path("metrics.json").read_text())
if (correct, len(y), correct / len(y)) != (
    metrics["correct"], metrics["test"], metrics["accuracy"]
):
    raise SystemExit("Results differ from metrics.json")
