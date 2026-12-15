import csv
from collections import defaultdict

counts = defaultdict(lambda: defaultdict(int))

with open(
    "dcsass_split_manifest.csv",
    newline="",
    encoding="utf-8-sig"
) as f:

    for row in csv.DictReader(f):

        activity = row["activity"]
        split = row["split"]
        label = int(row["label"])

        class_name = "Normal" if label == 0 else "Abnormal"

        counts[activity][(split, class_name)] += 1

print("\n========== ACTIVITY DISTRIBUTION ==========")

for activity in sorted(counts):

    print(f"\n{activity.upper()}")

    for split in ["train", "val", "test"]:

        normal = counts[activity][(split, "Normal")]
        abnormal = counts[activity][(split, "Abnormal")]

        print(
            f"{split:5} | Normal: {normal:4} | "
            f"Abnormal: {abnormal:4} | "
            f"Total: {normal + abnormal:4}"
        )

print("\nDistribution analysis completed.")