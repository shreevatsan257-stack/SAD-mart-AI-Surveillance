
import sys
import multiprocessing
from pathlib import Path

if __name__ == "__main__":
    multiprocessing.freeze_support()

import torch
import torch.nn as nn
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import (
    f1_score,
    classification_report,
    confusion_matrix,
    accuracy_score
)

from dataset import CachedFeatureDataset
from model import SuspiciousActivityLSTM


# ==========================================
# CONFIGURATION
# ==========================================

FEATURE_DIM = 1280
SEQ_LEN = 8
HIDDEN_SIZE = 64
NUM_LAYERS = 1

LR = 3e-4
WEIGHT_DECAY = 1e-3
BATCH_SIZE = 16

MAX_EPOCHS = 60
MIN_EPOCHS = 10
PATIENCE = 8

THRESHOLD = 0.45

BASE_DIR = Path(__file__).resolve().parent
SAVE_DIR = BASE_DIR / "models"
SAVE_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ==========================================
# EARLY STOPPING
# ==========================================

class EarlyStopping:

    def __init__(self, patience=8, min_delta=0.001, min_epochs=10):
        self.patience = patience
        self.min_delta = min_delta
        self.min_epochs = min_epochs

        self.best_score = None
        self.counter = 0
        self.triggered = False

    def step(self, val_f1, current_epoch):

        improved = False

        if self.best_score is None or val_f1 > self.best_score + self.min_delta:

            self.best_score = val_f1
            self.counter = 0
            improved = True

        elif current_epoch >= self.min_epochs:

            self.counter += 1

            print(f"EarlyStopping: {self.counter}/{self.patience}")

            if self.counter >= self.patience:
                self.triggered = True

        return improved


# ==========================================
# WEIGHTED SAMPLER
# ==========================================

def make_weighted_sampler(dataset):

    labels = [int(label) for _, label in dataset.samples]

    class_counts = [
        labels.count(0),
        labels.count(1)
    ]

    if 0 in class_counts:
        raise ValueError("Both classes must be present.")

    weights = [
        1.0 / class_counts[label]
        for label in labels
    ]

    return WeightedRandomSampler(
        weights,
        num_samples=len(weights),
        replacement=True
    )


# ==========================================
# RUN ONE EPOCH
# ==========================================

def run_epoch(model, loader, criterion, optimizer=None, phase="train"):

    if len(loader.dataset) == 0:
        raise ValueError(f"No samples available for {phase}.")

    model.train() if phase == "train" else model.eval()

    total_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.set_grad_enabled(phase == "train"):

        for feats, labels in loader:

            feats = feats.to(DEVICE)
            labels = labels.to(DEVICE)

            logits = model(feats).squeeze(1)

            loss = criterion(logits, labels)

            if phase == "train":

                optimizer.zero_grad()

                loss.backward()

                nn.utils.clip_grad_norm_(
                    model.parameters(),
                    1.0
                )

                optimizer.step()

            total_loss += loss.item() * feats.size(0)

            probabilities = torch.sigmoid(logits).detach().cpu().numpy()

            predictions = (probabilities >= THRESHOLD).astype(int)

            all_preds.extend(predictions.tolist())

            all_labels.extend(
                labels.cpu().numpy().astype(int).tolist()
            )

    avg_loss = total_loss / len(loader.dataset)

    f1 = f1_score(
        all_labels,
        all_preds,
        zero_division=0
    )

    accuracy = accuracy_score(all_labels, all_preds)

    return avg_loss, f1, accuracy, all_preds, all_labels


# ==========================================
# PLOT TRAINING CURVES
# ==========================================

def plot_curves(history, save_path):

    epochs = range(1, len(history["train_f1"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, history["train_loss"], label="Train loss")
    axes[0].plot(epochs, history["val_loss"], label="Validation loss")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(epochs, history["train_f1"], label="Train F1")
    axes[1].plot(epochs, history["val_f1"], label="Validation F1")
    axes[1].set_title("F1 Score")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

    print(f"Training curves saved: {save_path}")


# ==========================================
# TRAINING
# ==========================================

def train():

    print("=" * 55)
    print("SAD-MART SUSPICIOUS ACTIVITY DETECTION")
    print("=" * 55)

    print("Device:", DEVICE)

    # Load datasets

    train_ds = CachedFeatureDataset(
        split="train",
        augment=True
    )

    val_ds = CachedFeatureDataset(
        split="val",
        augment=False
    )

    test_ds = CachedFeatureDataset(
        split="test",
        augment=False
    )

    if len(train_ds) == 0 or len(val_ds) == 0 or len(test_ds) == 0:
        raise ValueError("One or more datasets are empty. Check feature caches.")

    print("\nDataset sizes:")
    print("Training:", len(train_ds))
    print("Validation:", len(val_ds))
    print("Testing:", len(test_ds))

    # Data loaders

    sampler = make_weighted_sampler(train_ds)

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=0
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # Model

    model = SuspiciousActivityLSTM(
        feature_dim=FEATURE_DIM,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS
    ).to(DEVICE)

    # Weighted sampler handles class balancing.
    # Therefore, no additional pos_weight is used.

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=4
    )

    early_stop = EarlyStopping(
        patience=PATIENCE,
        min_epochs=MIN_EPOCHS
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_f1": [],
        "val_f1": []
    }

    best_model_path = SAVE_DIR / "best_model_stratified.pth"

    print("\nStarting training...")
    print("Maximum epochs:", MAX_EPOCHS)
    print("Batch size:", BATCH_SIZE)
    print("Learning rate:", LR)

    # Training loop

    for epoch in range(1, MAX_EPOCHS + 1):

        train_loss, train_f1, train_acc, _, _ = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            "train"
        )

        val_loss, val_f1, val_acc, _, _ = run_epoch(
            model,
            val_loader,
            criterion,
            phase="val"
        )

        scheduler.step(val_f1)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        history["train_f1"].append(train_f1)
        history["val_f1"].append(val_f1)

        gap = train_f1 - val_f1

        warning = " OVERFITTING WARNING" if gap > 0.15 else ""

        print(
            f"\nEpoch {epoch:02d}/{MAX_EPOCHS}"
            f" | Train Loss: {train_loss:.4f}"
            f" | Train F1: {train_f1:.4f}"
            f" | Train Acc: {train_acc:.4f}"
            f" | Val Loss: {val_loss:.4f}"
            f" | Val F1: {val_f1:.4f}"
            f" | Val Acc: {val_acc:.4f}"
            f"{warning}"
        )

        improved = early_stop.step(val_f1, epoch)

        if improved:

            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "val_f1": val_f1,
                    "threshold": THRESHOLD,
                    "feature_dim": FEATURE_DIM,
                    "hidden_size": HIDDEN_SIZE,
                    "num_layers": NUM_LAYERS
                },
                best_model_path
            )

            print("Best model checkpoint saved.")

        if early_stop.triggered:

            print("\nEarly stopping triggered.")
            break

    # ======================================
    # LOAD BEST CHECKPOINT
    # ======================================

    print("\nLoading best model checkpoint...")

    if not best_model_path.exists():
        raise FileNotFoundError("Best model checkpoint was not created.")

    checkpoint = torch.load(
        best_model_path,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state"])

    print("Best epoch:", checkpoint["epoch"])
    print("Best validation F1:", checkpoint["val_f1"])

    # ======================================
    # FINAL VALIDATION EVALUATION
    # ======================================

    print("\n" + "=" * 55)
    print("FINAL VALIDATION EVALUATION")
    print("=" * 55)

    _, val_f1, val_acc, val_preds, val_labels = run_epoch(
        model,
        val_loader,
        criterion,
        phase="val"
    )

    print("Validation F1:", round(val_f1, 4))
    print("Validation Accuracy:", round(val_acc, 4))

    print(
        classification_report(
            val_labels,
            val_preds,
            labels=[0, 1],
            target_names=["normal", "abnormal"],
            zero_division=0
        )
    )

    # ======================================
    # FINAL TEST EVALUATION
    # ======================================

    print("\n" + "=" * 55)
    print("FINAL TEST EVALUATION")
    print("=" * 55)

    _, test_f1, test_acc, test_preds, test_labels = run_epoch(
        model,
        test_loader,
        criterion,
        phase="test"
    )

    print("Test F1:", round(test_f1, 4))
    print("Test Accuracy:", round(test_acc, 4))

    print(
        classification_report(
            test_labels,
            test_preds,
            labels=[0, 1],
            target_names=["normal", "abnormal"],
            zero_division=0
        )
    )

    cm = confusion_matrix(
        test_labels,
        test_preds,
        labels=[0, 1]
    )

    print("Test Confusion Matrix:")
    print(cm)

    print(f"TN: {cm[0, 0]}")
    print(f"FP: {cm[0, 1]}")
    print(f"FN: {cm[1, 0]}")
    print(f"TP: {cm[1, 1]}")

    # Save training curves

    plot_curves(
        history,
        SAVE_DIR / "training_curves_stratified.png"
    )

    print("\n" + "=" * 55)
    print("TRAINING AND EVALUATION COMPLETED")
    print("=" * 55)

    print("Best model:", best_model_path)


if __name__ == "__main__":
    train()
