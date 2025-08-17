import os
import pickle
import numpy as np

# Path to the pickle file
pkl_path = "/home/umusa/JMODT/result.pkl"
output_dir = "/home/umusa/JMODT/centerpoint_raw_txt"
os.makedirs(output_dir, exist_ok=True)

# Load the pickle file
with open(pkl_path, "rb") as f:
    result_list = pickle.load(f)

print(f"Loaded {len(result_list)} frames")

# Iterate through each detection entry
for i, det in enumerate(result_list):
    frame_id = det['frame_id']  # e.g., "0016_000000"
    boxes = det['boxes_lidar']  # (N, 7)
    scores = det['score']       # (N,)

    if boxes is None or len(boxes) == 0:
        continue

    # Format: x y z yaw l w h score
    lines = []
    for box, score in zip(boxes, scores):
        x, y, z, dx, dy, dz, yaw = box
        lines.append(f"{x:.4f} {y:.4f} {z:.4f} {yaw:.4f} {dx:.4f} {dy:.4f} {dz:.4f} {score:.4f}")

    # Save as one file per frame_id
    out_path = os.path.join(output_dir, f"{frame_id}.txt")
    with open(out_path, "w") as out_f:
        out_f.write("\n".join(lines))

print("✅ Exported all frames to raw .txt files using full frame_id naming.")
