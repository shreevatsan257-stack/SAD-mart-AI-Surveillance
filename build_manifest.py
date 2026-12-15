import csv
from pathlib import Path
from collections import Counter

# Dataset location
DATASET_DIR = (
    Path.home()
    / "Downloads"
    / "archive"
    / "DCSASS Dataset"
    / "DCSASS Dataset"
)

LABEL_DIR = DATASET_DIR / "Labels"

# Initial experiment categories
SELECTED_CATEGORIES = [
    "Shoplifting",
    "Stealing",
    "Fighting",
    "Robbery",
    "Assault"
]

OUTPUT_FILE = Path(__file__).resolve().parent / "dcsass_manifest.csv"

records = []
missing_files = []
label_counts = Counter()

for category in SELECTED_CATEGORIES:

    csv_file = LABEL_DIR / f"{category}.csv"
    category_dir = DATASET_DIR / category

    with open(csv_file, newline="") as file:
        reader = csv.reader(file)

        for row in reader:

            if len(row) != 3:
                continue

            video_name, activity, label = row

            if label not in ("0", "1"):
                continue

            # Original source-video group
            group_id = video_name.rsplit("_", 1)[0]

            video_path = (
                category_dir
                / f"{group_id}.mp4"
                / f"{video_name}.mp4"
            )

            if not video_path.exists():
                missing_files.append(video_name)
                continue

            records.append({
                "video_path": str(video_path),
                "video_name": video_name,
                "group_id": group_id,
                "activity": activity,
                "label": int(label)
            })

            label_counts[(category, label)] += 1


# Save manifest
fieldnames = [
    "video_path",
    "video_name",
    "group_id",
    "activity",
    "label"
]

with open(OUTPUT_FILE, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(records)


print("\n========== MANIFEST SUMMARY ==========")

for category in SELECTED_CATEGORIES:

    normal = label_counts[(category, "0")]
    abnormal = label_counts[(category, "1")]

    print(f"\n{category}")
    print("Normal:", normal)
    print("Abnormal:", abnormal)
    print("Total:", normal + abnormal)

print("\nTotal usable clips:", len(records))
print("Missing clips:", len(missing_files))
print("Manifest saved:", OUTPUT_FILE)