# # KITTI-to-YOLOv8 Converter Script for 'Car' and 'Pedestrian' Objects
# import os
# import shutil
# from PIL import Image

# # --- Configuration ---
# KITTI_ROOT = "data/tracking/training"
# YOLO_ROOT = "data/yolo_dataset"
# IMAGE_DIR = os.path.join(YOLO_ROOT, "images/train")
# LABEL_DIR = os.path.join(YOLO_ROOT, "labels/train")

# CLASS_MAP = {
#     "Car": 0,
#     "Pedestrian": 1
# }

# # --- Create Directories ---
# os.makedirs(IMAGE_DIR, exist_ok=True)
# os.makedirs(LABEL_DIR, exist_ok=True)

# # --- Load All Sequences ---
# image_sequences = os.listdir(os.path.join(KITTI_ROOT, "image_02"))

# for seq in image_sequences:
#     image_seq_dir = os.path.join(KITTI_ROOT, "image_02", seq)
#     label_path = os.path.join(KITTI_ROOT, "label_02", f"{seq}.txt")
    
#     if not os.path.exists(label_path):
#         continue  # skip sequences with no labels

#     with open(label_path, 'r') as f:
#         annotations = f.readlines()

#     # Group annotations by frame
#     frame_map = {}
#     for line in annotations:
#         fields = line.strip().split()
#         frame = int(fields[0])
#         obj_type = fields[2]
#         if obj_type not in CLASS_MAP:
#             continue  # Skip unwanted classes

#         bbox = list(map(float, fields[6:10]))  # x1, y1, x2, y2

#         img_path = os.path.join(image_seq_dir, f"{str(frame).zfill(6)}.png")
#         if not os.path.exists(img_path):
#             continue  # skip missing frames

#         if frame not in frame_map:
#             frame_map[frame] = []

#         frame_map[frame].append((CLASS_MAP[obj_type], bbox))

#     for frame, objs in frame_map.items():
#         img_name = f"{seq}_{str(frame).zfill(6)}.png"
#         src_img_path = os.path.join(image_seq_dir, f"{str(frame).zfill(6)}.png")
#         dst_img_path = os.path.join(IMAGE_DIR, img_name)

#         # Copy image
#         shutil.copy(src_img_path, dst_img_path)

#         # Get image size
#         with Image.open(src_img_path) as img:
#             w, h = img.size

#         # Write YOLO label
#         label_lines = []
#         for class_id, (x1, y1, x2, y2) in objs:
#             xc = ((x1 + x2) / 2) / w
#             yc = ((y1 + y2) / 2) / h
#             bw = (x2 - x1) / w
#             bh = (y2 - y1) / h
#             label_lines.append(f"{class_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

#         with open(os.path.join(LABEL_DIR, img_name.replace(".png", ".txt")), 'w') as f:
#             f.write("\n".join(label_lines))

# print("✅ KITTI tracking dataset converted to YOLO format with 'Car' and 'Pedestrian'.")


# KITTI-to-YOLOv8 Converter (Split by Sequence for Detection + Tracking)
import os
import shutil
from PIL import Image

# --- Configuration ---
KITTI_ROOT = "data/tracking/training"
YOLO_ROOT = "data/yolo_dataset"
IMAGES_TRAIN = os.path.join(YOLO_ROOT, "images/train")
IMAGES_VAL = os.path.join(YOLO_ROOT, "images/val")
LABELS_TRAIN = os.path.join(YOLO_ROOT, "labels/train")
LABELS_VAL = os.path.join(YOLO_ROOT, "labels/val")

CLASS_MAP = {
    "Car": 0,
    "Pedestrian": 1
}

TRAIN_SEQUENCES = [f"{i:04d}" for i in range(16)]  # 0000–0015 for training
VAL_SEQUENCES = [f"{i:04d}" for i in range(16, 21)]  # 0016–0020 for validation

# --- Create Directories ---
for path in [IMAGES_TRAIN, IMAGES_VAL, LABELS_TRAIN, LABELS_VAL]:
    os.makedirs(path, exist_ok=True)

# --- Process Sequences ---
all_sequences = os.listdir(os.path.join(KITTI_ROOT, "image_02"))

for seq in all_sequences:
    image_seq_dir = os.path.join(KITTI_ROOT, "image_02", seq)
    label_path = os.path.join(KITTI_ROOT, "label_02", f"{seq}.txt")

    if not os.path.exists(label_path):
        continue

    target_image_dir = IMAGES_TRAIN if seq in TRAIN_SEQUENCES else IMAGES_VAL
    target_label_dir = LABELS_TRAIN if seq in TRAIN_SEQUENCES else LABELS_VAL

    with open(label_path, 'r') as f:
        annotations = f.readlines()

    # Group annotations by frame
    frame_map = {}
    for line in annotations:
        fields = line.strip().split()
        frame = int(fields[0])
        obj_type = fields[2]
        if obj_type not in CLASS_MAP:
            continue
        bbox = list(map(float, fields[6:10]))

        img_path = os.path.join(image_seq_dir, f"{str(frame).zfill(6)}.png")
        if not os.path.exists(img_path):
            continue

        if frame not in frame_map:
            frame_map[frame] = []
        frame_map[frame].append((CLASS_MAP[obj_type], bbox))

    for frame, objs in frame_map.items():
        img_name = f"{seq}_{str(frame).zfill(6)}.png"
        src_img_path = os.path.join(image_seq_dir, f"{str(frame).zfill(6)}.png")
        dst_img_path = os.path.join(target_image_dir, img_name)
        shutil.copy(src_img_path, dst_img_path)

        with Image.open(src_img_path) as img:
            w, h = img.size

        label_lines = []
        for class_id, (x1, y1, x2, y2) in objs:
            xc = ((x1 + x2) / 2) / w
            yc = ((y1 + y2) / 2) / h
            bw = (x2 - x1) / w
            bh = (y2 - y1) / h
            label_lines.append(f"{class_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

        label_file = os.path.join(target_label_dir, img_name.replace(".png", ".txt"))
        with open(label_file, 'w') as f:
            f.write("\n".join(label_lines))

print("✅ KITTI dataset converted to YOLO format with sequence-based split (Car + Pedestrian).")
