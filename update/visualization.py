import cv2
import numpy as np
from typing import Tuple, Dict
import pykitti
from jmodt.config import cfg
from update.data_loader import load_kitti_calib
from jmodt.tracking.tracker import track_objects_with_jmodt

def project_3d_to_2d(box: np.ndarray, calib: Dict) -> Tuple[int, int, int, int]:
    """Project 3D box to 2D image coordinates."""
    # Implement actual projection using calibration matrices
    # For now, use a placeholder
    x, y, z = box[:3]
    point = np.array([x, y, z, 1])
    point_cam = calib['Tr_velo_to_cam'] @ point
    point_cam = calib['R0_rect'] @ point_cam[:3]
    point_img = calib['P2'] @ np.append(point_cam, 1)
    point_img /= point_img[2]
    x1, y1 = int(point_img[0]), int(point_img[1])
    x2, y2 = x1 + 100, y1 + 100  # Dummy size
    return x1, y1, x2, y2

def save_tracking_video(sequence: str, num_frames: int, output_path: str):
    """Generate tracking video."""
    dataset = pykitti.tracking(cfg.TRAINING_DIR, sequence)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, 10.0, (1242, 375))
    
    tracks = track_objects_with_jmodt(num_frames, sequence)
    calib = load_kitti_calib(f"{cfg.TRAINING_DIR}/calib/{sequence}.txt")
    
    for frame_idx in range(num_frames):
        img = np.array(dataset.get_rgb(frame_idx)[0])
        frame_tracks = [t for t in tracks if t['frame'] == frame_idx]
        
        for trk in frame_tracks:
            x1, y1, x2, y2 = project_3d_to_2d(trk['box'], calib)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, f"ID: {trk['track_id']}", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        
        out.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    
    out.release()