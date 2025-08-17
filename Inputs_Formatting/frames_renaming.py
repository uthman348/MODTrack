# import os
# import shutil

# # Define input directories
# raw_3d_dir = "inputs/centerpoint_kitti_format_raw"
# raw_2d_dir = "inputs/yolo12_val_format_raw"
# target_3d_dir = "inputs/centerpoint_kitti_format"
# target_2d_dir = "inputs/yolo12_val_format"

# # Ensure the target directories exist
# os.makedirs(target_3d_dir, exist_ok=True)
# os.makedirs(target_2d_dir, exist_ok=True)

# # Function to extract KITTI sequence and frame index from filename
# def parse_kitti_frame(filename):
#     global_id = int(os.path.splitext(filename)[0])  # e.g. 16000023
#     seq_int = global_id // 1000000                  # e.g. 16
#     frame_id = global_id % 1000000                  # e.g. 23
#     seq_id = str(seq_int).zfill(4)                  # e.g. "0016"
#     frame_name = str(frame_id).zfill(6)             # e.g. "000023"
#     return seq_id, frame_name

# # Rename and move detection files
# def organize_detections(raw_dir, target_dir):
#     for filename in sorted(os.listdir(raw_dir)):
#         if not filename.endswith('.txt'):
#             continue
#         seq_id, frame_name = parse_kitti_frame(filename)
#         seq_path = os.path.join(target_dir, seq_id)
#         os.makedirs(seq_path, exist_ok=True)
#         src_path = os.path.join(raw_dir, filename)
#         dst_path = os.path.join(seq_path, f"{frame_name}.txt")
#         shutil.copy2(src_path, dst_path)

# # Process 3D and 2D detection sets
# organize_detections(raw_3d_dir, target_3d_dir)
# organize_detections(raw_2d_dir, target_2d_dir)

# print("All detection files renamed and organized by KITTI sequence.")


# import os
# import pickle

# # Load result.pkl
# pkl_path = "/home/umusa/JMODT/result.pkl"
# with open(pkl_path, "rb") as f:
#     result_list = pickle.load(f)  # List[Dict], 2550 entries total

# # Output directory root
# output_base = "/home/umusa/JMODT/EagerMOT/inputs/centerpoint_kitti_format"

# # Sequence information
# sequences = ["0016", "0017", "0018", "0019", "0020"]
# frames_per_sequence = 510  # 2550 / 5 = 510 frames per sequence

# # Loop through all frames
# for idx, det_dict in enumerate(result_list):
#     seq_idx = idx // frames_per_sequence
#     frame_idx = idx % frames_per_sequence
#     sequence = sequences[seq_idx]
    
#     if "bbox" not in det_dict or det_dict["bbox"] is None or len(det_dict["bbox"]) == 0:
#         continue

#     # Prepare output directory
#     seq_dir = os.path.join(output_base, sequence)
#     os.makedirs(seq_dir, exist_ok=True)

#     # Extract detections
#     detections = det_dict["bbox"]
#     scores = det_dict.get("score", [1.0] * len(detections))  # fallback scores

#     lines = []
#     for det, score in zip(detections, scores):
#         x, y, z, dx, dy, dz, yaw = det[:7]
#         l, w, h = dx, dy, dz
#         theta = yaw
#         class_id = 1  # default to 'Car'
#         lines.append(f"{class_id} {x:.4f} {y:.4f} {z:.4f} {theta:.4f} {l:.4f} {w:.4f} {h:.4f} {score:.4f}")

#     # Write to file
#     frame_name = f"{frame_idx:06d}.txt"
#     out_path = os.path.join(seq_dir, frame_name)
#     with open(out_path, "w") as out_f:
#         out_f.write("\n".join(lines))

# print("✅ All 3D detection frames saved in sequence folders 0016–0020.")

# import pickle

# # Load the result.pkl file
# pkl_path = "/home/umusa/JMODT/result.pkl"
# with open(pkl_path, "rb") as f:
#     result_list = pickle.load(f)

# print(f"Type of result_list: {type(result_list)}")
# print(f"Length of result_list: {len(result_list)}")
# print(f"Type of first entry: {type(result_list[0])}")

# # Print first few entries
# for idx, item in enumerate(result_list[:5]):
#     print(f"\n--- Frame {idx} ---")
#     for k, v in item.items():
#         print(f"{k}: {type(v)} - {v if isinstance(v, (list, tuple)) else 'shape=' + str(getattr(v, 'shape', 'N/A'))}")




import os
import pickle

# Paths
pkl_path = "/home/umusa/JMODT/result.pkl"
output_dir = "/home/umusa/JMODT/EagerMOT/inputs/centerpoint_kitti_format"
os.makedirs(output_dir, exist_ok=True)

# Load the pickle result list
with open(pkl_path, "rb") as f:
    result_list = pickle.load(f)

print(f"Loaded {len(result_list)} total frames.")

# Process and save detections
for global_frame_idx, det_dict in enumerate(result_list):
    seq_id = f"{global_frame_idx // 1000:04d}"       # e.g., 0016
    local_frame_id = global_frame_idx % 1000         # e.g., 000000 to 000999
    frame_name = f"{local_frame_id:06d}.txt"
    seq_dir = os.path.join(output_dir, seq_id)
    os.makedirs(seq_dir, exist_ok=True)

    # Extract 3D detections from boxes_lidar and scores
    boxes = det_dict.get("boxes_lidar", [])
    scores = det_dict.get("score", [])

    if len(boxes) == 0 or len(scores) == 0:
        continue

    lines = []
    for i in range(min(len(boxes), len(scores))):
        x, y, z, dx, dy, dz, yaw = boxes[i]
        l, w, h = dx, dy, dz
        score = scores[i]
        class_id = 1  # Car
        lines.append(f"{class_id} {x:.4f} {y:.4f} {z:.4f} {yaw:.4f} {l:.4f} {w:.4f} {h:.4f} {score:.4f}")

    with open(os.path.join(seq_dir, frame_name), "w") as f:
        f.write("\n".join(lines))

print("✅ CenterPoint 3D detections successfully saved to sequence folders.")

