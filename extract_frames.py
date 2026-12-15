import csv
import cv2
import numpy as np
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent
MANIFEST = BASE_DIR / "dcsass_split_manifest.csv"
OUTPUT_DIR = BASE_DIR / "dcsass_frames"

FRAMES_PER_CLIP = 8

# Label mapping
LABELS = {
    "0": "normal",
    "1": "abnormal"
}


def extract_frames(video_path, output_folder):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"Could not open: {video_path}")
        return False

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames < FRAMES_PER_CLIP:
        print(f"Not enough frames: {video_path}")
        cap.release()
        return False

    # Select 8 evenly spaced frame positions
    frame_indices = np.linspace(
        0,
        total_frames - 1,
        FRAMES_PER_CLIP,
        dtype=int
    )

    output_folder.mkdir(parents=True, exist_ok=True)

    success = True

    for i, frame_index in enumerate(frame_indices):

        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))

        ret, frame = cap.read()

        if not ret:
            success = False
            break

        frame_path = output_folder / f"frame_{i:02d}.jpg"

        if not cv2.imwrite(str(frame_path), frame):
            success = False
            break

    cap.release()

    if not success:
        # Remove incomplete extraction
        for file in output_folder.glob("frame_*.jpg"):
            file.unlink()

        return False

    return True


def main():

    if not MANIFEST.exists():
        print("Split manifest not found!")
        return

    with open(MANIFEST, newline="") as f:
        rows = list(csv.DictReader(f))

    print("Total clips:", len(rows))
    print("Starting frame extraction...\n")

    completed = 0
    skipped = 0
    failed = 0

    for index, row in enumerate(rows, start=1):

        video_path = Path(row["video_path"])

        split = row["split"]
        label = LABELS[row["label"]]
        video_name = row["video_name"]

        output_folder = (
            OUTPUT_DIR / split / label / video_name
        )

        # Skip already completed clips
        existing_frames = list(
            output_folder.glob("frame_*.jpg")
        ) if output_folder.exists() else []

        if len(existing_frames) == FRAMES_PER_CLIP:
            skipped += 1
            continue

        # Remove incomplete previous extraction
        if output_folder.exists():
            for file in output_folder.glob("frame_*.jpg"):
                file.unlink()

        if not video_path.exists():
            print(f"Missing video: {video_path}")
            failed += 1
            continue

        if extract_frames(video_path, output_folder):
            completed += 1
        else:
            failed += 1

        if index % 100 == 0:
            print(
                f"Processed {index}/{len(rows)} | "
                f"Completed: {completed} | "
                f"Failed: {failed}"
            )

    print("\n========== EXTRACTION SUMMARY ==========")
    print("Successfully extracted:", completed)
    print("Already extracted:", skipped)
    print("Failed:", failed)
    print("Total clips:", len(rows))
    print("Expected frames:", (completed + skipped) * FRAMES_PER_CLIP)
    print("Output folder:", OUTPUT_DIR)


if __name__ == "__main__":
    main()