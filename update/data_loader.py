import os
import numpy as np
import torch
import pykitti
from typing import List, Dict, Tuple

# Import cfg from jmodt.config for accessing paths
from jmodt.config import cfg

def load_sample_mappings(sequence: str, split: str = "training") -> Tuple[Dict, Dict]:
    """Load sample2frame and seq2sample mappings."""
    base_dir = cfg.TRAINING_DIR if split == "training" else cfg.TESTING_DIR
    sample2frame = {}
    seq2sample = {}
    
    with open(os.path.join(base_dir, "sample2frame.txt"), 'r') as f:
        for line in f:
            sample, frame = line.strip().split()
            sample2frame[int(sample)] = int(frame)
    
    with open(os.path.join(base_dir, "seq2sample.txt"), 'r') as f:
        for line in f:
            seq, sample = line.strip().split()
            if seq == sequence:
                seq2sample[seq] = int(sample)
    
    return sample2frame, seq2sample

def load_kitti_frame(frame_idx: int, sequence: str, split: str = "training") -> Tuple[torch.Tensor, torch.Tensor]:
    """Load KITTI frame (image and LiDAR) for EPNet input."""
    base_dir = cfg.TRAINING_DIR if split == "training" else cfg.TESTING_DIR
    dataset = pykitti.tracking(base_dir, sequence)
    
    # Adjust for image_2 naming
    img = np.array(dataset.get_rgb(frame_idx)[0])  # RGB image
    img_tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0  # HWC to CHW, normalize
    
    # Load LiDAR
    lidar = np.array(dataset.get_velo(frame_idx))  # [x, y, z, intensity]
    lidar_tensor = torch.from_numpy(lidar).float()
    
    return img_tensor, lidar_tensor

# def load_kitti_calib(calib_path: str) -> Dict[str, np.ndarray]:
#     """Load KITTI calibration matrices."""
#     with open(calib_path, 'r') as f:
#         lines = f.readlines()
#     calib = {}
#     for line in lines:
#         if ':' not in line:
#             continue    
#         key, values = line.split(':', 1)
#         calib[key.strip()] = np.array([float(x) for x in values.split()])
#     calib['P2'] = calib['P2'].reshape(3, 4)
#     calib['R0_rect'] = calib['R0_rect'].reshape(3, 3)
#     calib['Tr_velo_to_cam'] = calib['Tr_velo_to_cam'].reshape(3, 4)
#     return calib

def load_kitti_calib(calib_path: str) -> Dict[str, np.ndarray]:
    """Load KITTI calibration matrices with proper key normalization."""
    with open(calib_path, 'r') as f:
        lines = f.readlines()

    calib = {}
    for line in lines:
        if ':' in line:
            key, values = line.split(':', 1)
        elif 'R_rect' in line:
            key = 'R_rect'
            values = line.replace('R_rect', '').strip()
        elif 'Tr_velo_cam' in line:
            key = 'Tr_velo_cam'
            values = line.replace('Tr_velo_cam', '').strip()
        else:
            continue
        calib[key.strip()] = np.array([float(x) for x in values.split()])

    # Normalize key names for consistency
    if 'P2' in calib:
        calib['P2'] = calib['P2'].reshape(3, 4)
    if 'R_rect' in calib:
        calib['R0_rect'] = calib['R_rect'].reshape(3, 3)
    if 'Tr_velo_cam' in calib:
        calib['Tr_velo_to_cam'] = calib['Tr_velo_cam'].reshape(3, 4)

    return calib


# def load_kitti_labels(label_dir: str, sequence: str) -> List[Dict]:
#     """Load KITTI ground truth labels from label_2."""
#     label_file = os.path.join(label_dir, f"{sequence}.txt")
#     gt_tracks = []
#     with open(label_file, 'r') as f:
#         for line in f:
#             parts = line.strip().split()
#             frame, track_id, obj_type, _, _, _, _, _, _, _, x, y, z, h, w, l, ry = parts[:17]
#             if obj_type.lower() != 'car':
#                 continue
#             gt_tracks.append({
#                 'frame': int(frame),
#                 'track_id': int(track_id),
#                 'box': [float(x), float(y), float(z), float(l), float(w), float(h), float(ry)]
#             })
#     return gt_tracks


def load_kitti_labels(label_dir: str, sequence: str) -> List[Dict]:
    """Load KITTI ground truth labels from label_2."""
    label_file = os.path.join(label_dir, f"{sequence}.txt")
    gt_tracks = []
    with open(label_file, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 16:
                continue  # skip malformed lines
            frame = int(parts[0])
            track_id = int(parts[1])
            obj_type = parts[2]
            if obj_type.lower() != 'car':
                continue
            x, y, z = float(parts[11]), float(parts[12]), float(parts[13])
            h, w, l = float(parts[8]), float(parts[9]), float(parts[10])
            ry = float(parts[14]) if len(parts) > 14 else 0.0
            gt_tracks.append({
                'frame': frame,
                'track_id': track_id,
                'box': [x, y, z, l, w, h, ry]
            })
    return gt_tracks