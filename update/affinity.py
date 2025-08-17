import numpy as np
from typing import List, Dict
from jmodt.config import cfg

def compute_3d_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """Compute 3D IoU between two boxes [x, y, z, l, w, h, a]."""
    # Implement actual 3D IoU calculation here
    # For simplicity, we'll use a placeholder calculation
    vol1 = box1[3] * box1[4] * box1[5]
    vol2 = box2[3] * box2[4] * box2[5]
    intersection = min(vol1, vol2) * 0.5  # Dummy intersection
    union = vol1 + vol2 - intersection
    return intersection / union

def compute_3d_diou(box_d: np.ndarray, box_k: np.ndarray) -> float:
    """Compute 3D-DIoU affinity."""
    center_d, center_k = box_d[:3], box_k[:3]
    rho = np.linalg.norm(center_d - center_k)
    l = np.linalg.norm(np.max([box_d[3:6], box_k[3:6]], axis=0))
    dis_term = 1 - rho / l
    iou = compute_3d_iou(box_d, box_k)
    return dis_term + iou

def compute_affinity(detections: List[Dict], tracks: List[Dict], appearance_scores: np.ndarray) -> np.ndarray:
    """Compute combined appearance and motion affinity."""
    diou_aff = np.zeros((len(detections), len(tracks)))
    for d, det in enumerate(detections):
        for k, trk in enumerate(tracks):
            diou_aff[d, k] = compute_3d_diou(det['box'], trk['box'])
    affinity = cfg.ALPHA * appearance_scores + cfg.BETA * diou_aff
    return affinity