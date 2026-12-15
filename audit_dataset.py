import csv
from pathlib import Path
from collections import Counter

BASE_DIR = (
    Path.home()
    / "Downloads"
    / "archive"
    / "DCSASS Dataset"
    / "DCSASS Dataset"
)

LABEL_DIR = BASE_DIR / "Labels"

total_normal = 0
total_abnormal = 0
total_missing = 0
total_found = 0

for csv_file in LABEL_DIR.glob("*.csv"):

    category = csv_file.stem
    category_dir = BASE_DIR / category

    counts = Counter()
    missing = 0
    found = 0

    with open(csv_file, newline="") as file:
        reader = csv.reader(file)

        for row in reader:

            if len(row) != 3:
                continue

            video_name, activity, label = row

            counts[label] += 1

            # Remove the final segment number
            parent_name = video_name.rsplit("_", 1)[0]

            video_path = (
                category_dir
                / f"{parent_name}.mp4"
                / f"{video_name}.mp4"
            )

            if video_path.exists():
                found += 1
            else:
                missing += 1

    total_normal += counts["0"]
    total_abnormal += counts["1"]
    total_missing += missing
    total_found += found

    print(f"\n{category}")
    print("Normal:", counts["0"])
    print("Abnormal:", counts["1"])
    print("Found:", found)
    print("Missing:", missing)

print("\n========== DATASET SUMMARY ==========")
print("Normal clips:", total_normal)
print("Abnormal clips:", total_abnormal)
print("Found files:", total_found)
print("Missing files:", total_missing)