import csv
import shutil
from pathlib import Path

files = [
    Path("dcsass_manifest.csv"),
    Path("dcsass_split_manifest.csv")
]

for file in files:

    if not file.exists():
        print(f"Missing file: {file}")
        continue

    # Create backup before modifying
    backup = Path(str(file) + ".backup")
    shutil.copy2(file, backup)

    with open(file, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)

    original_count = len(rows)

    # Remove exact duplicate video paths
    unique_rows = []
    seen = set()

    for row in rows:
        key = row["video_path"]

        if key not in seen:
            seen.add(key)
            unique_rows.append(row)

    # Save cleaned manifest
    with open(file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(unique_rows)

    print(f"\nFile: {file}")
    print("Original records:", original_count)
    print("Remaining records:", len(unique_rows))
    print("Duplicates removed:", original_count - len(unique_rows))
    print("Backup:", backup)

print("\nManifest cleanup completed!")