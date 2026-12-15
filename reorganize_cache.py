import shutil
import csv
from pathlib import Path
from collections import Counter, defaultdict

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / "cache"
MANIFEST = BASE_DIR / "dcsass_split_manifest.csv"

# Read new manifest
with open(MANIFEST, newline="", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

# Build video-name mapping
mapping = {}

for row in rows:
    name = row["video_name"] + ".npy"

    split = row["split"]
    label = int(row["label"])

    class_name = "normal" if label == 0 else "abnormal"

    if name in mapping:
        raise ValueError(f"Duplicate video name: {name}")

    mapping[name] = (split, class_name)

# Find existing cache files
existing_files = {}

for path in CACHE_DIR.glob("*/*/*.npy"):

    if path.name in existing_files:
        raise ValueError(f"Duplicate cache file: {path.name}")

    existing_files[path.name] = path

# Validate files
missing = set(mapping) - set(existing_files)
extra = set(existing_files) - set(mapping)

if missing or extra:
    print("Missing cache files:", len(missing))
    print("Extra cache files:", len(extra))

    if missing:
        print("Examples:", list(missing)[:5])

    if extra:
        print("Examples:", list(extra)[:5])

    raise RuntimeError("Cache validation failed. No files moved.")

# Plan moves
moves = []
counts = Counter()

for name, (split, class_name) in mapping.items():

    source = existing_files[name]

    destination = (
        CACHE_DIR / split / class_name / name
    )

    if source.resolve() == destination.resolve():
        continue

    if destination.exists():
        raise FileExistsError(destination)

    moves.append((source, destination))
    counts[(split, class_name)] += 1

print("\n========== CACHE REORGANIZATION DRY RUN ==========")

print("Manifest entries:", len(rows))
print("Existing cache files:", len(existing_files))
print("Files requiring movement:", len(moves))
print("Files already correctly placed:", len(rows) - len(moves))

print("\nDestination distribution:")

for split in ["train", "val", "test"]:
    for class_name in ["normal", "abnormal"]:
        print(
            f"{split:5} | {class_name:8} | "
            f"{counts[(split, class_name)]}"
        )

print("\nDRY RUN SUCCESSFUL.")
print("No files have been moved.")
# Confirm before moving files
choice = input("\nMove these files now? (yes/no): ").strip().lower()

if choice == "yes":

    moved = 0

    for source, destination in moves:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(destination))
        moved += 1

    print(f"\nSuccessfully moved {moved} files.")

    # Final verification
    for split in ["train", "val", "test"]:
        for class_name in ["normal", "abnormal"]:
            folder = CACHE_DIR / split / class_name
            count = len(list(folder.glob("*.npy")))

            print(f"{split:5} | {class_name:8} | {count}")

    print("\nCACHE REORGANIZATION COMPLETED.")

else:
    print("\nNo files were moved.")