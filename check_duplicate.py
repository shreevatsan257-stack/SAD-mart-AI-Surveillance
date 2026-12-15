import csv
from pathlib import Path
from collections import Counter

labels = {
    "0": "normal",
    "1": "abnormal"
}

with open("dcsass_split_manifest.csv", newline="") as f:
    rows = list(csv.DictReader(f))

total_frames = 0
incorrect = []

split_counts = Counter()
class_counts = Counter()

for row in rows:

    folder = (
        Path("dcsass_frames")
        / row["split"]
        / labels[row["label"]]
        / row["video_name"]
    )

    frames = list(folder.glob("frame_*.jpg"))

    total_frames += len(frames)

    split_counts[row["split"]] += 1
    class_counts[(row["split"], labels[row["label"]])] += 1

    if len(frames) != 8:
        incorrect.append((row["video_name"], len(frames)))

print("========== FINAL DATASET AUDIT ==========")
print("Total clips:", len(rows))
print("Total frames:", total_frames)
print("Incorrect clip folders:", len(incorrect))

print("\nSplit distribution:")
for split in ["train", "val", "test"]:
    print(split, ":", split_counts[split])

print("\nClass distribution:")
for split in ["train", "val", "test"]:
    print(
        split,
        "Normal:", class_counts[(split, "normal")],
        "Abnormal:", class_counts[(split, "abnormal")]
    )

print("\nAudit:", "PASSED" if not incorrect and total_frames == len(rows) * 8 else "FAILED")