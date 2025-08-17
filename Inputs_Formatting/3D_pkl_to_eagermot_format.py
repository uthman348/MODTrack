import os
import pickle
import numpy as np
from tqdm import tqdm

# Path to input and output
pkl_path = "/home/umusa/JMODT/result.pkl"
output_dir = "/home/umusa/JMODT/EagerMOT/inputs/centerpoint_kitti_format"

# Class mapping based on your YOLO convention
CLASS_NAME_TO_ID = {
    "Car": 0,
    "Pedestrian": 1
}

# Create output directory if not exists
os.makedirs(output_dir, exist_ok=True)

# Load the .pkl result
with open(pkl_path, "rb") as f:
    result_list = pickle.load(f)

print(f"✅ Loaded {len(result_list)} frames")

# Process each frame entry
for frame_data in tqdm(result_list, desc="Converting frames"):
    frame_id = frame_data["frame_id"]  # e.g., "0016000000"
    seq_id = frame_id[:4]              # "0016"
    frame_name = frame_id[4:]          # "000000"

    # Output path: inputs/centerpoint_kitti_format/0016/000000.txt
    seq_dir = os.path.join(output_dir, seq_id)
    os.makedirs(seq_dir, exist_ok=True)
    output_file = os.path.join(seq_dir, f"{frame_name}.txt")

    # For each object in this frame
    lines = []
    for i in range(len(frame_data["score"])):
        name = frame_data["name"][i]
        if name not in CLASS_NAME_TO_ID:
            continue  # skip other classes

        class_id = CLASS_NAME_TO_ID[name]
        x, y, z = frame_data["location"][i]
        l, w, h = frame_data["dimensions"][i]  # hwl
        l, w, h = float(l), float(w), float(h)
        yaw = float(frame_data["rotation_y"][i])
        score = float(frame_data["score"][i])

        # Format: <cls_id> <x> <y> <z> <yaw> <l> <w> <h> <score>
        lines.append(f"{class_id} {x:.4f} {y:.4f} {z:.4f} {yaw:.4f} {l:.4f} {w:.4f} {h:.4f} {score:.4f}")

    # Save file if there are valid detections
    if lines:
        with open(output_file, "w") as out_f:
            out_f.write("\n".join(lines))

print("✅ CenterPoint detections converted successfully for EagerMOT.")
