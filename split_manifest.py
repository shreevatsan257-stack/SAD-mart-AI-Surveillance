import csv
import random
import shutil
from pathlib import Path
from collections import defaultdict, Counter

random.seed(42)

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "dcsass_manifest.csv"
OUTPUT_FILE = BASE_DIR / "dcsass_split_manifest.csv"

# Target proportions
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Read manifest
with open(INPUT_FILE, newline="", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

if not rows:
    raise ValueError("Manifest is empty.")

# Group clips by original source video
groups = defaultdict(list)

for row in rows:
    groups[row["group_id"]].append(row)

print("Total clips:", len(rows))
print("Original source videos:", len(groups))

# Activity-label combinations
categories = sorted({
    (row["activity"], row["label"])
    for row in rows
})

# Count total samples for each combination
total_counts = Counter(
    (row["activity"], row["label"])
    for row in rows
)

def split_score(selected_rows, target_ratio):
    """
    Measures how closely a candidate split matches
    the target activity-label distribution.
    """

    counts = Counter(
        (row["activity"], row["label"])
        for row in selected_rows
    )

    score = 0

    for category in categories:
        expected = total_counts[category] * target_ratio
        actual = counts[category]

        score += abs(actual - expected) / max(expected, 1)

    expected_size = len(rows) * target_ratio

    score += abs(len(selected_rows) - expected_size) / expected_size

    return score


def find_best_split(available_groups, target_ratio, group_ratio):

    group_ids = list(available_groups.keys())

    best_groups = None
    best_score = float("inf")

    for attempt in range(1000):

        random.shuffle(group_ids)

        selected_count = max(
            1,
            round(len(group_ids) * group_ratio)
        )

        selected_ids = set(group_ids[:selected_count])

        selected_rows = [
            row
            for gid in selected_ids
            for row in available_groups[gid]
        ]

        score = split_score(selected_rows, target_ratio)

        if score < best_score:
            best_score = score
            best_groups = selected_ids.copy()

    return best_groups


# First: select test groups
test_groups = find_best_split(
    groups,
    TEST_RATIO,
    TEST_RATIO
)

remaining_groups = {
    gid: clips
    for gid, clips in groups.items()
    if gid not in test_groups
}

# Second: select validation groups
val_group_ratio = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)

val_groups = find_best_split(
    remaining_groups,
    VAL_RATIO / (TRAIN_RATIO + VAL_RATIO),
    val_group_ratio
)

# Remaining groups go to training
train_groups = set(remaining_groups.keys()) - val_groups

# Assign splits
for row in rows:

    gid = row["group_id"]

    if gid in train_groups:
        row["split"] = "train"

    elif gid in val_groups:
        row["split"] = "val"

    else:
        row["split"] = "test"


# Verify no group leakage
group_splits = defaultdict(set)

for row in rows:
    group_splits[row["group_id"]].add(row["split"])

leakage = [
    gid
    for gid, splits in group_splits.items()
    if len(splits) > 1
]

if leakage:
    raise RuntimeError("Group leakage detected!")


# Display results
print("\n========== NEW SPLIT SUMMARY ==========")

for split in ["train", "val", "test"]:

    selected = [
        row for row in rows
        if row["split"] == split
    ]

    normal = sum(int(r["label"]) == 0 for r in selected)
    abnormal = sum(int(r["label"]) == 1 for r in selected)

    print(
        f"{split.upper():5} | "
        f"Clips: {len(selected):4} | "
        f"Normal: {normal:4} | "
        f"Abnormal: {abnormal:4}"
    )


print("\n========== ACTIVITY DISTRIBUTION ==========")

for split in ["train", "val", "test"]:

    print(f"\n{split.upper()}")

    for activity in sorted(set(r["activity"] for r in rows)):

        selected = [
            r for r in rows
            if r["split"] == split
            and r["activity"] == activity
        ]

        normal = sum(int(r["label"]) == 0 for r in selected)
        abnormal = sum(int(r["label"]) == 1 for r in selected)

        print(
            f"{activity:15} "
            f"Normal: {normal:4} "
            f"Abnormal: {abnormal:4}"
        )


# Save new manifest only after successful validation
if OUTPUT_FILE.exists():

    backup = BASE_DIR / "dcsass_split_manifest_before_stratified.csv"

    if not backup.exists():
        shutil.copy2(OUTPUT_FILE, backup)

    print("\nPrevious split manifest backed up.")

with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=rows[0].keys()
    )

    writer.writeheader()
    writer.writerows(rows)


print("\nGroup leakage:", len(leakage))
print("Total clips:", len(rows))
print("New split manifest saved successfully.")