import os
import shutil

# Source directory (where the original files are)
raw_dir = "/home/umusa/JMODT/eagermot_formatted_detections"

# Target directory (EagerMOT formatted structure)
target_dir = "/home/umusa/JMODT/EagerMOT/inputs/yolo12_val_format"
os.makedirs(target_dir, exist_ok=True)

# Loop through each file
for filename in sorted(os.listdir(raw_dir)):
    if filename.endswith(".txt") and "_" in filename:
        try:
            seq_id, frame_id = filename.replace(".txt", "").split("_")
            frame_name = frame_id.zfill(6) + ".txt"

            # Create directory for the sequence
            seq_path = os.path.join(target_dir, seq_id)
            os.makedirs(seq_path, exist_ok=True)

            # Copy and rename the file
            src_file = os.path.join(raw_dir, filename)
            dst_file = os.path.join(seq_path, frame_name)
            shutil.copy2(src_file, dst_file)
        except Exception as e:
            print(f"Failed to process {filename}: {e}")
