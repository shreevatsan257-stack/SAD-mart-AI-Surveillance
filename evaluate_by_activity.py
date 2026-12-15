import csv
import torch
import numpy as np

from pathlib import Path
from torch.utils.data import DataLoader
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score
)

from dataset import CachedFeatureDataset
from model import SuspiciousActivityLSTM

BASE_DIR = Path(__file__).resolve().parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
THRESHOLD = 0.45

# Load activity mapping
manifest_path = BASE_DIR / "dcsass_split_manifest.csv"

activity_map = {}

with open(manifest_path, newline="", encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        if row["split"] == "test":
            activity_map[row["video_name"]] = row["activity"]

# Load model
checkpoint = torch.load(
    BASE_DIR / "models" / "best_model_stratified.pth",
    map_location=DEVICE,
    weights_only=False
)

model = SuspiciousActivityLSTM(
    feature_dim=checkpoint["feature_dim"],
    hidden_size=checkpoint["hidden_size"],
    num_layers=checkpoint["num_layers"]
).to(DEVICE)

model.load_state_dict(checkpoint["model_state"])
model.eval()

# Load test dataset
test_ds = CachedFeatureDataset("test", augment=False)

loader = DataLoader(
    test_ds,
    batch_size=16,
    shuffle=False,
    num_workers=0
)

results = {}
sample_index = 0

with torch.no_grad():

    for features, labels in loader:

        features = features.to(DEVICE)

        probabilities = torch.sigmoid(
            model(features).squeeze(1)
        ).cpu().numpy()

        labels = labels.numpy().astype(int)

        for i in range(len(labels)):

            path, _ = test_ds.samples[sample_index]
            video_name = Path(path).stem

            activity = activity_map.get(video_name)

            if activity is None:
                raise ValueError(
                    f"Activity not found: {video_name}"
                )

            if activity not in results:
                results[activity] = {
                    "actual": [],
                    "predicted": []
                }

            prediction = int(
                probabilities[i] >= THRESHOLD
            )

            results[activity]["actual"].append(
                int(labels[i])
            )

            results[activity]["predicted"].append(
                prediction
            )

            sample_index += 1

# Print activity-wise results
print("\n========== ACTIVITY-WISE TEST EVALUATION ==========")

for activity in sorted(results):

    actual = np.array(results[activity]["actual"])
    predicted = np.array(results[activity]["predicted"])

    print(f"\n========== {activity.upper()} ==========")

    print("Samples:", len(actual))
    print("Accuracy:", round(
        accuracy_score(actual, predicted), 4
    ))

    print("F1:", round(
        f1_score(actual, predicted, zero_division=0), 4
    ))

    print(classification_report(
        actual,
        predicted,
        labels=[0, 1],
        target_names=["normal", "abnormal"],
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(actual, predicted, labels=[0, 1]))

print("\nActivity-wise evaluation completed.")
