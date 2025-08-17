import os

input_dir = "/home/umusa/JMODT/eagermot_formatted_detections"
output_dir = "/home/umusa/JMODT/EagerMOT/inputs/yolo12_val_format"
os.makedirs(output_dir, exist_ok=True)

for fname in sorted(os.listdir(input_dir)):
    if not fname.endswith(".txt"):
        continue

    # Parse: 0016_000123.txt → seq=16, frame=123
    seq, frame = fname.replace(".txt", "").split("_")
    global_frame_id = int(seq) * 100000 + int(frame)

    input_path = os.path.join(input_dir, fname)
    output_path = os.path.join(output_dir, f"{global_frame_id:07d}.txt")

    with open(input_path, 'r') as f_in, open(output_path, 'w') as f_out:
        for line in f_in:
            parts = line.strip().split()
            if len(parts) != 6:
                continue
            # Replace local frame_id with global one
            _, x1, y1, x2, y2, score = parts
            new_line = f"{global_frame_id} {x1} {y1} {x2} {y2} {score}\n"
            f_out.write(new_line)

print("YOLOv12 detections converted to EagerMOT format.")
