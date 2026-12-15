import cv2
import torch
from ultralytics import YOLO
from torchvision import transforms

from dataset import (
    get_clip_folders,
    get_person_crop,
    build_feature_extractor,
    DEVICE
)

# Select one training clip
clips = get_clip_folders("train", "normal")
clip = clips[0]

print("Testing clip:", clip.name)

# Load models
yolo = YOLO("yolov8n.pt")
extractor = build_feature_extractor()

# Image preprocessing
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

features = []

# Process 8 frames
for frame_path in sorted(clip.glob("frame_*.jpg")):

    frame = cv2.imread(str(frame_path))

    if frame is None:
        raise ValueError(f"Cannot read {frame_path}")

    frame_rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    crop = get_person_crop(yolo, frame_rgb)

    tensor = transform(crop).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = extractor(tensor)

    features.append(output.cpu())

# Combine features
features = torch.cat(features, dim=0)

print("\nFeature extraction successful!")
print("Feature shape:", features.shape)
print("Expected shape: torch.Size([8, 1280])")  