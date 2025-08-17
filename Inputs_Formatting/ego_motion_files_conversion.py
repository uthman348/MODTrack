import os
import numpy as np

# Set path to your ego motion directory
ego_motion_dir = "/home/umusa/JMODT/data/tracking/ego_motion"

# Loop over all 21 sequences
for seq_id in range(21):
    npy_file = os.path.join(ego_motion_dir, f"{seq_id:04d}.npy")
    txt_file = os.path.join(ego_motion_dir, f"{seq_id:04d}.txt")

    # Skip if .npy file doesn't exist
    if not os.path.isfile(npy_file):
        print(f"Missing {npy_file}, skipping...")
        continue

    # Load and write
    ego_motions = np.load(npy_file)
    with open(txt_file, "w") as f:
        for transform in ego_motions:
            line = " ".join(f"{v:.12e}" for v in transform.flatten())
            f.write(line + "\n")

    print(f"Converted {npy_file} -> {txt_file}")
