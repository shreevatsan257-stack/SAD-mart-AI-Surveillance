import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torchvision import models, transforms
from ultralytics import YOLO
from pathlib import Path
import random
from tqdm import tqdm

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
DATA_ROOT    = r"C:\Users\hp\Downloads\web_scrapping\my_mart_data"
CACHE_DIR    = r"C:\Users\hp\Downloads\web_scrapping\src\cache"
SEQ_LEN      = 8
FRAME_STRIDE = 1
IMG_SIZE     = 224
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"

CLASSES = {
    "suspicious_activity": 1,
    "normal_activity":     0,
}

# ─────────────────────────────────────────────
# TRANSFORMS
# ─────────────────────────────────────────────
train_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

val_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


# ─────────────────────────────────────────────
# CNN FEATURE EXTRACTOR
# ─────────────────────────────────────────────
def build_feature_extractor():
    backbone  = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    extractor = nn.Sequential(
        *list(backbone.children())[:-1],
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten()
    )
    for p in extractor.parameters():
        p.requires_grad = False
    extractor.eval()
    return extractor.to(DEVICE)


# ─────────────────────────────────────────────
# YOLO PERSON CROP
# ─────────────────────────────────────────────
def get_person_crop(yolo_model, frame_rgb, pad=10):
    results = yolo_model(frame_rgb, classes=[0], verbose=False)
    boxes   = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return frame_rgb
    areas = [(b[2]-b[0])*(b[3]-b[1]) for b in boxes.xyxy.cpu().numpy()]
    best      = int(np.argmax(areas))
    x1,y1,x2,y2 = boxes.xyxy[best].cpu().numpy().astype(int)
    h, w      = frame_rgb.shape[:2]
    x1 = max(0, x1-pad); y1 = max(0, y1-pad)
    x2 = min(w, x2+pad); y2 = min(h, y2+pad)
    crop = frame_rgb[y1:y2, x1:x2]
    return crop if crop.size > 0 else frame_rgb


# ─────────────────────────────────────────────
# NUMERIC SORT  (_0, _10, _100 correct order)
# ─────────────────────────────────────────────
def numeric_sort_key(p):
    stem  = Path(p).stem
    parts = stem.rsplit("_", 1)
    return int(parts[-1]) if len(parts) > 1 and parts[-1].isdigit() else 0


# ─────────────────────────────────────────────
# GROUP FRAMES INTO SEQUENCES
# ─────────────────────────────────────────────
def group_frames_into_sequences(frame_paths, seq_len, stride):
    sampled   = frame_paths[::stride]
    sequences = []
    for i in range(0, len(sampled) - seq_len + 1, seq_len):
        chunk = sampled[i: i + seq_len]
        if len(chunk) == seq_len:
            sequences.append(chunk)
    return sequences


# ─────────────────────────────────────────────
# CACHE BUILDER
# ─────────────────────────────────────────────
def extract_and_cache(split="train"):
    os.makedirs(CACHE_DIR, exist_ok=True)
    yolo = YOLO("yolov8n.pt")
    cnn  = build_feature_extractor()
    tfm  = train_transform if split == "train" else val_transform
    total = 0

    for class_name, label in CLASSES.items():
        class_dir = Path(DATA_ROOT) / split / class_name
        if not class_dir.exists():
            print(f"[WARN] {class_dir} not found — skipping.")
            continue

        all_frames = sorted(class_dir.glob("*.png"), key=numeric_sort_key)
        if not all_frames:
            print(f"[WARN] No PNGs in {class_dir}")
            continue

        print(f"\n[{split.upper()}] {class_name}: {len(all_frames)} frames")
        sequences = group_frames_into_sequences(all_frames, SEQ_LEN, FRAME_STRIDE)
        print(f"  -> {len(sequences)} sequences of {SEQ_LEN} frames each")

        cache_class_dir = Path(CACHE_DIR) / split / class_name
        cache_class_dir.mkdir(parents=True, exist_ok=True)

        for seq_idx, frame_paths in enumerate(
                tqdm(sequences, desc=f"  Caching {class_name}")):
            cache_path = cache_class_dir / f"seq_{seq_idx:05d}.npy"
            if cache_path.exists():
                total += 1
                continue

            tensors = []
            for fp in frame_paths:
                img = cv2.imread(str(fp))
                if img is None:
                    continue
                img  = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                crop = get_person_crop(yolo, img)
                tensors.append(tfm(crop))

            if len(tensors) != SEQ_LEN:
                continue

            batch = torch.stack(tensors).to(DEVICE)
            with torch.no_grad():
                feats = cnn(batch).cpu().numpy()

            np.save(str(cache_path), feats)
            total += 1

    print(f"\n[{split}] Done — {total} sequences cached.")


# ─────────────────────────────────────────────
# PYTORCH DATASET
# ─────────────────────────────────────────────
class CachedFeatureDataset(Dataset):
    def __init__(self, split="train", augment=False):
        self.augment = augment
        self.samples = []

        for class_name, label in CLASSES.items():
            cache_dir = Path(CACHE_DIR) / split / class_name
            if not cache_dir.exists():
                continue
            for npy in sorted(cache_dir.glob("*.npy")):
                self.samples.append((str(npy), label))

        random.shuffle(self.samples)
        n_susp   = sum(1 for _, l in self.samples if l == 1)
        n_normal = sum(1 for _, l in self.samples if l == 0)
        print(f"[Dataset:{split}] {len(self.samples)} sequences  "
              f"| suspicious={n_susp}  normal={n_normal}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        npy_path, label = self.samples[idx]
        feats = np.load(npy_path).astype(np.float32)

        # Stronger augmentation to fight overfitting
        if self.augment and random.random() < 0.6:      # increased from 0.4
            feats = np.roll(feats, random.randint(1, 4), axis=0)  # increased range
        if self.augment and random.random() < 0.5:      # increased from 0.3
            feats += np.random.normal(0, 0.05, feats.shape).astype(np.float32)  # more noise
        if self.augment and random.random() < 0.3:      # NEW: random feature dropout
            mask  = np.random.binomial(1, 0.9, feats.shape).astype(np.float32)
            feats = feats * mask

        return (torch.tensor(feats),
                torch.tensor(label, dtype=torch.float32))


def get_class_weights(dataset):
    labels       = [l for _, l in dataset.samples]
    n_normal     = labels.count(0)
    n_suspicious = labels.count(1)
    pos_weight   = n_normal / max(n_suspicious, 1)
    print(f"[Weights] pos_weight={pos_weight:.2f}  "
          f"(normal={n_normal}, suspicious={n_suspicious})")
    return torch.tensor([pos_weight])


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=== Building TRAIN cache ===")
    extract_and_cache("train")
    print("\n=== Building VAL cache ===")
    extract_and_cache("val")
    print("\nDone — run train.py next.")