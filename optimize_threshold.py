
import torch
import numpy as np

from torch.utils.data import DataLoader
from sklearn.metrics import (
    f1_score,
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report
)

from dataset import CachedFeatureDataset
from model import SuspiciousActivityLSTM

# Configuration
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 16

CHECKPOINT_PATH = "models/best_model_stratified.pth"

# Load trained model
checkpoint = torch.load(
    CHECKPOINT_PATH,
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

print("Model loaded successfully.")
print("Original training threshold:", checkpoint["threshold"])

# Load validation and test datasets
val_ds = CachedFeatureDataset("val", augment=False)
test_ds = CachedFeatureDataset("test", augment=False)

val_loader = DataLoader(
    val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
)

test_loader = DataLoader(
    test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
)

# Collect probabilities and actual labels
def collect_predictions(loader):

    probabilities = []
    actual_labels = []

    model.eval()

    with torch.no_grad():
        for features, labels in loader:

            features = features.to(DEVICE)

            logits = model(features).squeeze(1)
            probs = torch.sigmoid(logits)

            probabilities.extend(probs.cpu().numpy())
            actual_labels.extend(labels.numpy())

    return np.array(probabilities), np.array(actual_labels).astype(int)

val_probs, val_labels = collect_predictions(val_loader)
test_probs, test_labels = collect_predictions(test_loader)

# Find best threshold using validation balanced accuracy

from sklearn.metrics import balanced_accuracy_score

results = []

print("\n========== VALIDATION THRESHOLD SEARCH ==========")

for threshold in np.arange(0.10, 0.91, 0.01):

    predictions = (val_probs >= threshold).astype(int)

    f1 = f1_score(
        val_labels,
        predictions,
        zero_division=0
    )

    precision = precision_score(
        val_labels,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        val_labels,
        predictions,
        zero_division=0
    )

    balanced_acc = balanced_accuracy_score(
        val_labels,
        predictions
    )

    results.append({
        "threshold": round(float(threshold), 2),
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "balanced_accuracy": balanced_acc
    })

# Sort by balanced accuracy
results.sort(
    key=lambda x: x["balanced_accuracy"],
    reverse=True
)

print("\nTOP 10 THRESHOLDS (VALIDATION):")

for result in results[:10]:

    print(
        f"Threshold: {result['threshold']:.2f}"
        f" | F1: {result['f1']:.4f}"
        f" | Precision: {result['precision']:.4f}"
        f" | Recall: {result['recall']:.4f}"
        f" | Balanced Accuracy: "
        f"{result['balanced_accuracy']:.4f}"
    )

best_threshold = results[0]["threshold"]

print("\nSelected threshold:", best_threshold)
print(
    "Best balanced accuracy:",
    round(results[0]["balanced_accuracy"], 4)
)
# Final validation metrics
val_preds = (val_probs >= best_threshold).astype(int)

print("\n========== VALIDATION RESULTS ==========")
print("F1:", round(f1_score(val_labels, val_preds), 4))
print("Accuracy:", round(accuracy_score(val_labels, val_preds), 4))
print("Precision:", round(precision_score(val_labels, val_preds, zero_division=0), 4))
print("Recall:", round(recall_score(val_labels, val_preds, zero_division=0), 4))

# Evaluate test set using the selected validation threshold
test_preds = (test_probs >= best_threshold).astype(int)

print("\n========== FINAL TEST RESULTS ==========")
print("Threshold:", best_threshold)
print("F1:", round(f1_score(test_labels, test_preds), 4))
print("Accuracy:", round(accuracy_score(test_labels, test_preds), 4))
print("Precision:", round(precision_score(test_labels, test_preds, zero_division=0), 4))
print("Recall:", round(recall_score(test_labels, test_preds, zero_division=0), 4))

print("\nClassification Report:")
print(
    classification_report(
        test_labels,
        test_preds,
        labels=[0, 1],
        target_names=["normal", "abnormal"],
        zero_division=0
    )
)

cm = confusion_matrix(test_labels, test_preds, labels=[0, 1])

print("Confusion Matrix:")
print(cm)

print("TN:", cm[0, 0])
print("FP:", cm[0, 1])
print("FN:", cm[1, 0])
print("TP:", cm[1, 1])

print("\nThreshold optimization completed.")