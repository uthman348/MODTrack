import numpy as np
import os
import glob
import re

def convert_yolo_detections(input_dir, output_base_dir, confidence=0.90):
    """
    Convert all YOLO normalized detections to pixel coordinates for EagerMOT across all sequences and frames.

    Args:
        input_dir (str): Path to input YOLO detections (e.g., '/home/umusa/JMODT/yolo_inference_results/val_predictions/labels').
        output_base_dir (str): Base path for output (e.g., '/home/umusa/JMODT/EagerMOT/inputs/yolo12_val').
        confidence (float): Confidence score to assign (default: 0.90).

    Input filename format: {SequenceNumber}_{FrameNumber}.txt (e.g., 0016_000000.txt)
    Input format: [class_id, x_center_norm, y_center_norm, width_norm, height_norm]
    Output filename format: {output_base_dir}/{SequenceNumber}/{FrameNumber}.txt
    Output format: [class_id, x_min, y_min, x_max, y_max, confidence]
    Class mapping: 0 (Car) → 0, 1 (Pedestrian) → 1 (no change)
    """
    # Sequence-specific image dimensions
    image_dims = {
        '0016': (1224, 370),
        '0017': (1224, 370),
        '0018': (1238, 376),
        '0019': (1238, 376),
        '0020': (1241, 376)
    }

    # Regular expression to match filename format: {SequenceNumber}_{FrameNumber}.txt
    filename_pattern = re.compile(r'(\d{4})_(\d{6})\.txt')

    # Find all input files
    input_files = sorted(glob.glob(os.path.join(input_dir, "*.txt")))
    if not input_files:
        raise FileNotFoundError(f"No .txt files found in {input_dir}")

    for input_file in input_files:
        # Extract sequence and frame number from filename
        filename = os.path.basename(input_file)
        match = filename_pattern.match(filename)
        if not match:
            print(f"[WARNING] Skipping invalid filename: {filename}")
            continue
        sequence, frame = match.groups()

        if sequence not in image_dims:
            print(f"[WARNING] Skipping unknown sequence {sequence} in {filename}")
            continue

        # Get image dimensions for the sequence
        image_width, image_height = image_dims[sequence]

        # Read input detections
        detections = []
        try:
            with open(input_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) != 5:
                        print(f"[WARNING] Skipping invalid line in {filename}: {line}")
                        continue
                    det = [float(x) for x in parts]
                    if det[0] not in [0, 1]:
                        print(f"[WARNING] Invalid class_id {det[0]} in {filename}: {line}")
                        continue
                    detections.append(det)
        except Exception as e:
            print(f"[ERROR] Failed to read {filename}: {e}")
            continue

        # Convert to pixel coordinates
        converted_dets = []
        for det in detections:
            class_id, x_center_norm, y_center_norm, width_norm, height_norm = det
            # Convert to pixel coordinates
            x_center = x_center_norm * image_width
            y_center = y_center_norm * image_height
            width = width_norm * image_width
            height = height_norm * image_height
            x_min = x_center - width / 2
            x_max = x_center + width / 2
            y_min = y_center - height / 2
            y_max = y_center + height / 2
            # Append converted detection with confidence
            converted_dets.append([class_id, x_min, y_min, x_max, y_max, confidence])

        # Save to output file
        output_dir = os.path.join(output_base_dir, sequence)
        os.makedirs(output_dir, exist_ok=True)
        output_file = os.path.join(output_dir, f"{frame}.txt")
        try:
            with open(output_file, 'w') as f:
                for det in converted_dets:
                    f.write(f"{int(det[0])} {det[1]:.2f} {det[2]:.2f} {det[3]:.2f} {det[4]:.2f} {det[5]:.4f}\n")
            print(f"[INFO] Converted {len(converted_dets)} detections for {filename} to {output_file}")
        except Exception as e:
            print(f"[ERROR] Failed to write {output_file}: {e}")
            continue

if __name__ == "__main__":
    input_dir = "/home/umusa/JMODT/yolo_inference_results/val_predictions/labels"
    output_base_dir = "/home/umusa/JMODT/EagerMOT/inputs/yolo12_val"
    convert_yolo_detections(input_dir, output_base_dir)