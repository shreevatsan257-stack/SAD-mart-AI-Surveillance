import cv2
import numpy as np
import torch
import torch.nn as nn
import random

from pathlib import Path
from torch.utils.data import Dataset
from torchvision import models, transforms
from ultralytics import YOLO
from tqdm import tqdm


# ==================================================
# CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_ROOT = BASE_DIR / "dcsass_frames"
CACHE_DIR = BASE_DIR / "cache"

SEQ_LEN = 8
IMG_SIZE = 224

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CLASSES = {
    "normal": 0,
    "abnormal": 1
}

SPLITS = ["train", "val", "test"]

print("Device:", DEVICE)


# ==================================================
# IMAGE TRANSFORMS
# ==================================================

image_transform = transforms.Compose([

    transforms.ToPILImage(),

    transforms.Resize((IMG_SIZE, IMG_SIZE)),

    transforms.ToTensor(),

    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )

])


# ==================================================
# MOBILENETV2 FEATURE EXTRACTOR
# ==================================================

def build_feature_extractor():

    print("\nLoading MobileNetV2...")

    backbone = models.mobilenet_v2(
        weights=models.MobileNet_V2_Weights.DEFAULT
    )

    extractor = nn.Sequential(
        backbone.features,
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten()
    )

    for parameter in extractor.parameters():
        parameter.requires_grad = False

    extractor.eval()

    extractor = extractor.to(DEVICE)

    print("MobileNetV2 loaded successfully.")

    return extractor


# ==================================================
# YOLO PERSON DETECTION AND CROPPING
# ==================================================

def get_person_crop(yolo_model, frame_rgb, pad=10):

    results = yolo_model(
        frame_rgb,
        classes=[0],
        verbose=False
    )

    boxes = results[0].boxes

    if boxes is None or len(boxes) == 0:
        return frame_rgb

    coordinates = boxes.xyxy.cpu().numpy()

    areas = []

    for box in coordinates:

        x1, y1, x2, y2 = box

        area = (x2 - x1) * (y2 - y1)

        areas.append(area)

    best = int(np.argmax(areas))

    x1, y1, x2, y2 = (
        coordinates[best].astype(int)
    )

    height, width = frame_rgb.shape[:2]

    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)

    x2 = min(width, x2 + pad)
    y2 = min(height, y2 + pad)

    crop = frame_rgb[y1:y2, x1:x2]

    if crop.size == 0:
        return frame_rgb

    return crop


# ==================================================
# FRAME SORTING
# ==================================================

def numeric_sort_key(path):

    return int(path.stem.split("_")[-1])


# ==================================================
# LOAD VIDEO CLIPS
# ==================================================

def get_clip_folders(split, class_name):

    class_dir = DATA_ROOT / split / class_name

    if not class_dir.exists():

        print("[WARNING] Missing directory:", class_dir)

        return []

    clip_folders = sorted(
        [
            folder
            for folder in class_dir.iterdir()
            if folder.is_dir()
        ]
    )

    return clip_folders


# ==================================================
# FEATURE CACHE BUILDER
# ==================================================

def extract_and_cache(split="train"):

    if split not in SPLITS:

        raise ValueError(
            f"Invalid split: {split}"
        )

    if not DATA_ROOT.exists():

        raise FileNotFoundError(
            f"Dataset not found: {DATA_ROOT}"
        )

    CACHE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n===================================")
    print(f"BUILDING {split.upper()} FEATURE CACHE")
    print("===================================")

    # Load models

    yolo = YOLO("yolov8n.pt")

    cnn = build_feature_extractor()

    total = 0
    skipped = 0
    failed = 0

    for class_name, label in CLASSES.items():

        clip_folders = get_clip_folders(
            split,
            class_name
        )

        print(
            f"\n[{split.upper()}] "
            f"{class_name}: "
            f"{len(clip_folders)} clips"
        )

        cache_class_dir = (
            CACHE_DIR / split / class_name
        )

        cache_class_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        for clip_folder in tqdm(
            clip_folders,
            desc=f"Processing {class_name}"
        ):

            clip_name = clip_folder.name

            cache_path = (
                cache_class_dir /
                f"{clip_name}.npy"
            )

            # Check existing cache

            if cache_path.exists():

                try:

                    cached = np.load(cache_path)

                    if cached.shape == (SEQ_LEN, 1280):

                        skipped += 1
                        continue

                except Exception:
                    pass

            # Get frames from this clip only

            frame_paths = sorted(
                clip_folder.glob("frame_*.jpg"),
                key=numeric_sort_key
            )

            if len(frame_paths) != SEQ_LEN:

                print(
                    f"\n[WARNING] Invalid frame count: "
                    f"{clip_name}"
                )

                failed += 1
                continue

            tensors = []

            # Process all 8 frames

            for frame_path in frame_paths:

                img = cv2.imread(str(frame_path))

                if img is None:
                    break

                img = cv2.cvtColor(
                    img,
                    cv2.COLOR_BGR2RGB
                )

                crop = get_person_crop(
                    yolo,
                    img
                )

                tensor = image_transform(crop)

                tensors.append(tensor)

            if len(tensors) != SEQ_LEN:

                failed += 1
                continue

            # MobileNetV2 feature extraction

            batch = torch.stack(tensors).to(DEVICE)

            with torch.inference_mode():

                features = cnn(batch)

            features = features.cpu().numpy()

            # Expected shape: (8, 1280)

            if features.shape != (SEQ_LEN, 1280):

                print(
                    f"\n[ERROR] Unexpected feature shape: "
                    f"{features.shape}"
                )

                failed += 1
                continue

            np.save(
                cache_path,
                features.astype(np.float32)
            )

            total += 1

    print("\n========== CACHE SUMMARY ==========")

    print("Split:", split)
    print("Newly cached:", total)
    print("Already cached:", skipped)
    print("Failed:", failed)

    print(
        "Total available:",
        total + skipped
    )


# ==================================================
# PYTORCH CACHED FEATURE DATASET
# ==================================================

class CachedFeatureDataset(Dataset):

    def __init__(
        self,
        split="train",
        augment=False
    ):

        if split not in SPLITS:

            raise ValueError(
                f"Invalid split: {split}"
            )

        self.augment = augment

        self.samples = []

        for class_name, label in CLASSES.items():

            cache_dir = (
                CACHE_DIR / split / class_name
            )

            if not cache_dir.exists():
                continue

            for npy in sorted(
                cache_dir.glob("*.npy")
            ):

                self.samples.append(
                    (str(npy), label)
                )

        random.shuffle(self.samples)

        normal_count = sum(
            1 for _, label in self.samples
            if label == 0
        )

        abnormal_count = sum(
            1 for _, label in self.samples
            if label == 1
        )

        print(
            f"\n[Dataset: {split}] "
            f"Total: {len(self.samples)} "
            f"| Normal: {normal_count} "
            f"| Abnormal: {abnormal_count}"
        )

    def __len__(self):

        return len(self.samples)

    def __getitem__(self, idx):

        npy_path, label = self.samples[idx]

        features = np.load(
            npy_path
        ).astype(np.float32)

        # Gaussian noise augmentation

        if self.augment and random.random() < 0.5:

            noise = np.random.normal(
                0,
                0.05,
                features.shape
            ).astype(np.float32)

            features += noise

        # Feature dropout

        if self.augment and random.random() < 0.3:

            mask = np.random.binomial(
                1,
                0.9,
                features.shape
            ).astype(np.float32)

            features *= mask

        return (

            torch.tensor(features),

            torch.tensor(
                label,
                dtype=torch.float32
            )

        )


# ==================================================
# CLASS WEIGHTS
# ==================================================

def get_class_weights(dataset):

    labels = [
        label
        for _, label in dataset.samples
    ]

    normal_count = labels.count(0)

    abnormal_count = labels.count(1)

    pos_weight = (
        normal_count /
        max(abnormal_count, 1)
    )

    print(
        f"\n[CLASS WEIGHTS] "
        f"pos_weight={pos_weight:.3f}"
    )

    return torch.tensor(
        [pos_weight],
        dtype=torch.float32
    )


# ==================================================
# MAIN
# ==================================================

if __name__ == "__main__":

    print("\nDCSASS DATASET FEATURE EXTRACTION")

    print("\n1. Training cache")

    extract_and_cache("train")

    print("\n2. Validation cache")

    extract_and_cache("val")

    print("\nFeature extraction preparation completed.")