import os
import sys
import multiprocessing
 
# Windows multiprocessing fix — MUST be before torch import
if __name__ == "__main__":
    multiprocessing.freeze_support()
 
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import f1_score, classification_report, confusion_matrix
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
 
sys.path.insert(0, str(Path(__file__).resolve().parent))
 
from dataset import CachedFeatureDataset, get_class_weights
from model   import SuspiciousActivityLSTM
 
# ─────────────────────────────────────────────
# HYPERPARAMETERS
# ─────────────────────────────────────────────
FEATURE_DIM  = 1280
SEQ_LEN      = 8
HIDDEN_SIZE  = 64        # reduced from 128
NUM_LAYERS   = 1         # reduced from 2
DROPOUT      = 0.6       # increased from 0.5
LR           = 3e-4      # reduced from 1e-3 (slower learning)
WEIGHT_DECAY = 1e-3      # increased from 1e-4 (stronger L2)
BATCH_SIZE   = 16        # increased from 8 (smoother gradients)
MAX_EPOCHS   = 60
MIN_EPOCHS   = 10
PATIENCE     = 8
THRESHOLD    = 0.45
SAVE_DIR     = r"C:\Users\hp\Downloads\web_scrapping\src\models"
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"
 
os.makedirs(SAVE_DIR, exist_ok=True)
 
 
# ─────────────────────────────────────────────
# EARLY STOPPING
# ─────────────────────────────────────────────
class EarlyStopping:
    def __init__(self, patience=8, min_delta=0.001, min_epochs=10):
        self.patience   = patience
        self.min_delta  = min_delta
        self.min_epochs = min_epochs
        self.best_score = None
        self.counter    = 0
        self.triggered  = False
 
    def step(self, val_f1, current_epoch):
        improved = False
        if self.best_score is None or val_f1 > self.best_score + self.min_delta:
            self.best_score = val_f1
            self.counter    = 0
            improved        = True
        else:
            if current_epoch >= self.min_epochs:
                self.counter += 1
                print(f"  EarlyStopping: {self.counter}/{self.patience}")
                if self.counter >= self.patience:
                    self.triggered = True
            else:
                print(f"  No improvement — EarlyStopping locked until epoch {self.min_epochs}")
        return improved
 
 
# ─────────────────────────────────────────────
# WEIGHTED SAMPLER
# ─────────────────────────────────────────────
def make_weighted_sampler(dataset):
    labels    = [l for _, l in dataset.samples]
    class_cnt = [labels.count(0), labels.count(1)]
    weights   = [1.0 / class_cnt[l] for l in labels]
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
 
 
# ─────────────────────────────────────────────
# ONE EPOCH
# ─────────────────────────────────────────────
def run_epoch(model, loader, criterion, optimizer=None, phase="train"):
    model.train() if phase == "train" else model.eval()
    total_loss, all_preds, all_labels = 0.0, [], []
 
    with torch.set_grad_enabled(phase == "train"):
        for feats, labels in loader:
            feats  = feats.to(DEVICE)
            labels = labels.to(DEVICE)
            logits = model(feats).squeeze(1)
            loss   = criterion(logits, labels)
 
            if phase == "train":
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
 
            total_loss += loss.item() * feats.size(0)
            probs  = torch.sigmoid(logits).detach().cpu().numpy()
            preds  = (probs >= THRESHOLD).astype(int)
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.cpu().numpy().astype(int).tolist())
 
    avg_loss = total_loss / len(loader.dataset)
    f1       = f1_score(all_labels, all_preds, zero_division=0)
    acc      = sum(p == l for p, l in zip(all_preds, all_labels)) / len(all_labels)
    return avg_loss, f1, acc, all_preds, all_labels
 
 
# ─────────────────────────────────────────────
# PLOT CURVES
# ─────────────────────────────────────────────
def plot_curves(history, save_path):
    epochs = range(1, len(history["train_f1"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, history["train_loss"], label="Train loss")
    axes[0].plot(epochs, history["val_loss"],   label="Val loss")
    axes[0].set_title("Loss"); axes[0].legend(); axes[0].grid(True)
    axes[1].plot(epochs, history["train_f1"], label="Train F1")
    axes[1].plot(epochs, history["val_f1"],   label="Val F1")
    axes[1].set_title("F1 Score"); axes[1].legend(); axes[1].grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"  Curves saved -> {save_path}")
 
 
# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def train():
    print(f"Using device: {DEVICE}")
 
    train_ds = CachedFeatureDataset(split="train", augment=True)
    val_ds   = CachedFeatureDataset(split="val",   augment=False)
 
    if len(train_ds) == 0:
        print("[ERROR] No training sequences found. Check CACHE_DIR in dataset.py")
        return
 
    sampler      = make_weighted_sampler(train_ds)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                              sampler=sampler, num_workers=0, pin_memory=False)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=0, pin_memory=False)
 
    model = SuspiciousActivityLSTM(
        feature_dim=FEATURE_DIM,
        hidden_size=HIDDEN_SIZE,
        num_layers =NUM_LAYERS,
        dropout    =DROPOUT,
    ).to(DEVICE)
 
    pos_weight = get_class_weights(train_ds).to(DEVICE)
    criterion  = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer  = torch.optim.Adam(model.parameters(),
                                  lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler  = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer, mode="max", factor=0.5, patience=4)
 
    early_stop      = EarlyStopping(patience=PATIENCE, min_epochs=MIN_EPOCHS)
    history         = {"train_loss": [], "val_loss": [],
                       "train_f1":   [], "val_f1":   []}
    best_model_path = Path(SAVE_DIR) / "best_model.pth"
 
    print(f"\n{'='*55}")
    print(f"  Training for up to {MAX_EPOCHS} epochs")
    print(f"  Min epochs : {MIN_EPOCHS} | Patience : {PATIENCE}")
    print(f"  LR={LR} | WD={WEIGHT_DECAY} | Dropout={DROPOUT}")
    print(f"  Hidden={HIDDEN_SIZE} | Layers={NUM_LAYERS} | Batch={BATCH_SIZE}")
    print(f"{'='*55}\n")
 
    for epoch in range(1, MAX_EPOCHS + 1):
        tr_loss, tr_f1, tr_acc, _, _ = run_epoch(
            model, train_loader, criterion, optimizer, "train")
        vl_loss, vl_f1, vl_acc, v_preds, v_labels = run_epoch(
            model, val_loader, criterion, phase="val")
 
        scheduler.step(vl_f1)
 
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(vl_loss)
        history["train_f1"].append(tr_f1)
        history["val_f1"].append(vl_f1)
 
        gap      = tr_f1 - vl_f1
        gap_flag = "  ⚠ overfitting" if gap > 0.15 else ""
 
        print(f"Epoch {epoch:02d}/{MAX_EPOCHS}"
              f"  | train loss={tr_loss:.4f} f1={tr_f1:.3f} acc={tr_acc:.3f}"
              f"  | val   loss={vl_loss:.4f} f1={vl_f1:.3f} acc={vl_acc:.3f}"
              f"  {gap_flag}")
 
        improved = early_stop.step(vl_f1, epoch)
        if improved:
            torch.save({
                "epoch":        epoch,
                "model_state":  model.state_dict(),
                "val_f1":       vl_f1,
                "threshold":    THRESHOLD,
                "feature_dim":  FEATURE_DIM,
                "hidden_size":  HIDDEN_SIZE,
                "num_layers":   NUM_LAYERS,
            }, best_model_path)
            print(f"  Best model saved (val_f1={vl_f1:.4f})")
 
        if early_stop.triggered:
            print(f"\n  Early stopping triggered at epoch {epoch}")
            break
 
    # ── Final report ──────────────────────────
    print(f"\n{'='*55}")
    print("  Final evaluation on validation set")
    print(f"{'='*55}")
    print(classification_report(v_labels, v_preds,
                                 target_names=["normal", "suspicious"]))
    cm = confusion_matrix(v_labels, v_preds)
    print(f"Confusion matrix:")
    print(f"  TN={cm[0,0]}  FP={cm[0,1]}")
    print(f"  FN={cm[1,0]}  TP={cm[1,1]}")
 
    plot_curves(history, Path(SAVE_DIR) / "training_curves.png")
    print(f"\nBest model -> {best_model_path}")
 
 
if __name__ == "__main__":
    train()
 