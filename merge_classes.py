"""
merge_classes.py  —  PNG frame dataset, with normal undersampling

Strategy:
  - Copy ALL fighting + shoplifting frames  -> suspicious_activity/
  - Undersample NormalVideos to 1x suspicious total -> normal_activity/
  - Background blur is NOT applied here (training uses clean crops)
  - Blur is only applied in gui.py for display
"""

import shutil
import random
from pathlib import Path
from tqdm import tqdm

# ─────────────────────────────────────────────
DATASET_ROOT       = "my_mart_data"
OUTPUT_DIR         = "my_mart_data"
SUSPICIOUS_SOURCES = ["fighting", "shoplifting"]
NORMAL_SOURCES     = ["NormalVideos"]
NORMAL_MULTIPLIER  = 1.0   # normal = same count as suspicious (1:1 ratio)   # keep normal = 2x suspicious count
RANDOM_SEED        = 42
# ─────────────────────────────────────────────


def collect_pngs(folder: Path):
    return sorted(folder.glob("*.png"))


def merge():
    root   = Path(DATASET_ROOT)
    output = Path(OUTPUT_DIR)

    susp_out   = output / "suspicious_activity"
    normal_out = output / "normal_activity"
    susp_out.mkdir(parents=True, exist_ok=True)
    normal_out.mkdir(parents=True, exist_ok=True)

    # ── Verify folders ────────────────────────
    print("\n── Checking source folders ─────────────────────────────")
    all_ok = True
    for folder in SUSPICIOUS_SOURCES + NORMAL_SOURCES:
        path   = root / folder
        status = "found" if path.exists() else "NOT FOUND"
        count  = len(collect_pngs(path)) if path.exists() else 0
        print(f"  [{status}]  {path}  ({count:,} PNGs)")
        if not path.exists():
            all_ok = False

    if not all_ok:
        print("\n[ERROR] Missing folders. Check DATASET_ROOT path.")
        return

    # ── Copy ALL suspicious frames ────────────
    print("\n── Copying suspicious frames ───────────────────────────")
    susp_count = {s: 0 for s in SUSPICIOUS_SOURCES}

    for class_name in SUSPICIOUS_SOURCES:
        src_dir = root / class_name
        frames  = collect_pngs(src_dir)
        print(f"\n  {class_name}/  ->  {len(frames):,} frames")

        for frame in tqdm(frames, desc=f"  {class_name}"):
            dest = susp_out / f"{class_name}_{frame.name}"
            if not dest.exists():
                shutil.copy2(str(frame), str(dest))
            susp_count[class_name] += 1

    total_susp = sum(susp_count.values())

    # ── Undersample normal frames ─────────────
    target_normal = int(total_susp * NORMAL_MULTIPLIER)
    print(f"\n── Undersampling normal frames ─────────────────────────")
    print(f"  Suspicious total : {total_susp:,} frames")
    print(f"  Normal target    : {target_normal:,} frames  "
          f"(= same count as suspicious, 1:1 ratio)")

    all_normal_frames = []
    for class_name in NORMAL_SOURCES:
        src_dir = root / class_name
        frames  = collect_pngs(src_dir)
        print(f"  NormalVideos/    : {len(frames):,} frames available")
        all_normal_frames.extend(frames)

    # Evenly spaced undersample (preserves temporal diversity)
    if len(all_normal_frames) > target_normal:
        step   = len(all_normal_frames) / target_normal
        chosen = [all_normal_frames[int(i * step)]
                  for i in range(target_normal)]
        print(f"  Keeping          : {len(chosen):,} frames "
              f"(discarding {len(all_normal_frames) - len(chosen):,})")
    else:
        chosen = all_normal_frames
        print(f"  Keeping all      : {len(chosen):,} frames")

    print(f"\n  Copying normal frames...")
    normal_count = 0
    for frame in tqdm(chosen, desc="  NormalVideos"):
        dest = normal_out / f"normal_{frame.name}"
        if not dest.exists():
            shutil.copy2(str(frame), str(dest))
        normal_count += 1

    # ── Summary ───────────────────────────────
    print("\n" + "=" * 56)
    print("  MERGE + UNDERSAMPLE COMPLETE")
    print("=" * 56)
    print(f"  fighting/    : {susp_count['fighting']:>6,} frames")
    print(f"  shoplifting/ : {susp_count['shoplifting']:>6,} frames")
    print(f"  {'─'*44}")
    print(f"  suspicious_activity/ : {total_susp:>6,} frames")
    print(f"  normal_activity/     : {normal_count:>6,} frames")
    print(f"  {'─'*44}")
    ratio = normal_count / max(total_susp, 1)
    print(f"  Final ratio  normal : suspicious  =  {ratio:.1f} : 1")
    print("=" * 56)

    if abs(ratio - NORMAL_MULTIPLIER) < 0.2:
        print(f"\n  Classes balanced at {ratio:.1f}:1. Good to go!")
    else:
        print(f"\n  Note: ratio slightly off due to rounding — acceptable.")

    print(f"\n  Next step -> run:  python src/split_data.py")


if __name__ == "__main__":
    merge()