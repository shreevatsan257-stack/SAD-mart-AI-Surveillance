import csv
from collections import defaultdict

counts = defaultdict(lambda: [0, 0])

with open("dcsass_split_manifest.csv", newline="", encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        key = (row["split"], row["activity"])
        label = int(row["label"])
        counts[key][label] += 1

for (split, activity), values in sorted(counts.items()):
    print(
        f"{split:5} | {activity:15} | "
        f"Normal: {values[0]:4} | "
        f"Abnormal: {values[1]:4}"
    )