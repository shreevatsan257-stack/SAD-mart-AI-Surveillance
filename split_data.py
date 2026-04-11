import shutil
import random
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm
 
# ─────────────────────────────────────────────
DATA_ROOT      = r"C:\Users\hp\Downloads\web_scrapping\my_mart_data"
SEQ_LEN        = 8
FRAME_STRIDE   = 1
TRAIN_RATIO    = 0.70
VAL_RATIO      = 0.15
RANDOM_SEED    = 42
MIN_TRAIN_SEQS = 50
# ─────────────────────────────────────────────
 
CLASSES = ["suspicious_activity", "normal_activity"]
 
 
def extract_video_id(filename: str) -> str:
    """
    'fighting_Fighting003_x264_0.png'   -> 'fighting_Fighting003_x264'
    'fighting_Fighting003_x264_140.png' -> 'fighting_Fighting003_x264'
 
    Strategy: strip the .png, then remove the last _NUMBER part.
    """
    stem  = Path(filename).stem          # e.g. "fighting_Fighting003_x264_140"
    parts = stem.rsplit("_", 1)          # split on LAST underscore only
    # parts[1] should be a number (frame index)
    if len(parts) == 2 and parts[1].isdigit():
        return parts[0]                  # "fighting_Fighting003_x264"
    return stem                          # fallback: use full stem
 
 
def group_frames_by_video(src_dir: Path):
    """Returns dict: video_id -> sorted list of frame paths (by frame number)."""
    video_frames = defaultdict(list)
    for png in src_dir.glob("*.png"):
        vid_id = extract_video_id(png.name)
        video_frames[vid_id].append(png)
 
    # Sort frames within each video by frame number (numeric sort)
    for vid_id in video_frames:
        video_frames[vid_id] = sorted(
            video_frames[vid_id],
            key=lambda p: int(p.stem.rsplit("_", 1)[-1])
            if p.stem.rsplit("_", 1)[-1].isdigit() else 0
        )
    return video_frames
 
 
def make_sequences(frames, seq_len, stride):
    """Group a video's frames into non-overlapping sequences."""
    sampled = frames[::stride]
    seqs = []
    for i in range(0, len(sampled) - seq_len + 1, seq_len):
        chunk = sampled[i: i + seq_len]
        if len(chunk) == seq_len:
            seqs.append(chunk)
    return seqs
 
 
def split_class(class_name, root, seed):
    src_dir = Path(root) / class_name
    if not src_dir.exists():
        print(f"  [WARN] {src_dir} not found.")
        return 0, 0, 0
 
    all_pngs     = list(src_dir.glob("*.png"))
    video_frames = group_frames_by_video(src_dir)
    video_ids    = sorted(video_frames.keys())
 
    print(f"\n  {class_name}: {len(all_pngs)} frames across {len(video_ids)} videos")
    for vid in video_ids[:5]:
        print(f"    {vid}  ({len(video_frames[vid])} frames)")
    if len(video_ids) > 5:
        print(f"    ... and {len(video_ids)-5} more videos")
 
    # Split at VIDEO level
    random.seed(seed)
    random.shuffle(video_ids)
 
    n       = len(video_ids)
    n_train = max(1, int(n * TRAIN_RATIO))
    n_val   = max(1, int(n * VAL_RATIO))
 
    split_videos = {
        "train": video_ids[:n_train],
        "val":   video_ids[n_train: n_train + n_val],
        "test":  video_ids[n_train + n_val:],
    }
 
    print(f"  Video split -> train:{len(split_videos['train'])}  "
          f"val:{len(split_videos['val'])}  "
          f"test:{len(split_videos['test'])}")
 
    seq_counts = {"train": 0, "val": 0, "test": 0}
 
    for split_name, vids in split_videos.items():
        dest_dir = Path(root) / split_name / class_name
        dest_dir.mkdir(parents=True, exist_ok=True)
 
        all_seqs = []
        for vid_id in vids:
            seqs = make_sequences(video_frames[vid_id], SEQ_LEN, FRAME_STRIDE)
            all_seqs.extend(seqs)
 
        seq_counts[split_name] = len(all_seqs)
 
        for seq_idx, frame_paths in enumerate(
                tqdm(all_seqs, desc=f"    -> {split_name}/{class_name}")):
            for frame_path in frame_paths:
                dest = dest_dir / f"seq{seq_idx:05d}_{frame_path.name}"
                if not dest.exists():
                    shutil.copy2(str(frame_path), str(dest))
 
    return seq_counts["train"], seq_counts["val"], seq_counts["test"]
 
 
def split_data():
    root = Path(DATA_ROOT)
 
    # Clean old splits
    for split in ["train", "val", "test"]:
        for cls in CLASSES:
            old_dir = root / split / cls
            if old_dir.exists():
                shutil.rmtree(str(old_dir))
                print(f"  Removed old {split}/{cls}/")
 
    print("\n── Splitting suspicious_activity ───────────────────────")
    s_tr, s_val, s_te = split_class("suspicious_activity", root, RANDOM_SEED)
 
    print("\n── Splitting normal_activity ────────────────────────────")
    n_tr, n_val, n_te = split_class("normal_activity", root, RANDOM_SEED)
 
    print("\n" + "=" * 60)
    print("  SPLIT COMPLETE  (video-aware, zero leakage)")
    print("=" * 60)
    print(f"  {'Class':<26} {'TRAIN':>6}  {'VAL':>6}  {'TEST':>6}  (sequences)")
    print(f"  {'─'*54}")
    print(f"  {'suspicious_activity':<26} {s_tr:>6}  {s_val:>6}  {s_te:>6}")
    print(f"  {'normal_activity':<26} {n_tr:>6}  {n_val:>6}  {n_te:>6}")
    print("=" * 60)
 
    batch_size       = 8
    total_train_seqs = s_tr + n_tr
    steps_per_epoch  = max(total_train_seqs // batch_size, 1)
 
    print(f"\n  Steps per epoch : ~{steps_per_epoch}")
    print(f"  At 15 epochs    : ~{steps_per_epoch * 15} gradient steps")
 
    if steps_per_epoch < 10:
        print(f"\n  WARNING: Very few steps. Reduce BATCH_SIZE to 4 in train.py")
    else:
        print(f"\n  Good — stable training expected.")
 
    print(f"\n  Next step -> python src/dataset.py")
 
 
if __name__ == "__main__":
    split_data()
 