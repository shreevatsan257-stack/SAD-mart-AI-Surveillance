import os
import glob
import numpy as np

# Set your paths here
MERGED_DIR = "my_mart_data"  # Folder where frames were merged
SEQ_DIR = "src\cache"     # Folder where .npy files are stored

def audit_dataset():
    print("--- 1. RAW FRAME COUNTS (Merged Dataset) ---")
    if os.path.exists(MERGED_DIR):
        for category in ['suspicious_activity', 'normal_activity']:
            path = os.path.join(MERGED_DIR, category)
            count = len(glob.glob(f"{path}/*.png"))
            print(f"{category}: {count} frames")
    else:
        print(f"Directory '{MERGED_DIR}' not found. Check your path.")

    print("\n--- 2. LSTM SEQUENCE COUNTS (Train/Val/Test Split) ---")
    if os.path.exists(SEQ_DIR):
        total_seqs = 0
        for split in ['train', 'val', 'test']:
            X = np.load(os.path.join(SEQ_DIR, f"X_{split}.npy"))
            y = np.load(os.path.join(SEQ_DIR, f"y_{split}.npy"))
            
            # Count class distribution in this split
            suspicious = np.sum(y == 1)
            normal = np.sum(y == 0)
            
            print(f"[{split.upper()} SET]")
            print(f"  Total Sequences: {len(y)}")
            print(f"  Suspicious (1): {suspicious}")
            print(f"  Normal (0):     {normal}")
            print("-" * 25)
            total_seqs += len(y)
        
        print(f"GRAND TOTAL SEQUENCES: {total_seqs}")
    else:
        print(f"Directory '{SEQ_DIR}' not found. Run your split_data.py first.")

if __name__ == "__main__":
    audit_dataset()