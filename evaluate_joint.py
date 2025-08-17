import os
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

from jmodt.config import cfg
from jmodt.detection.datasets.kitti_dataset import KittiDataset
from jmodt.detection.modeling.point_rcnn import PointRCNN
from jmodt.utils.calibration import Calibration
from update.Link_SEModels import LinkModel, StartEndModel
from jmodt.tracking.tracker_joint import TrackerJoint
from jmodt.tracking.kitti_evaluate import evaluate as evaluate_tracking

def run_joint_eval(sequence_ids):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load dataset
    dataset = KittiDataset(
        root_dir=cfg.DATA_ROOT,
        split='val',
        challenge='tracking',
        mode='EVAL'
    )

    # Initialize models
    detection_model = PointRCNN(num_classes=2, use_xyz=True, mode='EVAL').to(device)
    link_model = LinkModel(feat_dim=512).to(device)
    se_model = StartEndModel(feat_dim=512).to(device)

    # Load checkpoint
    checkpoint = torch.load(cfg.MODEL_CKPT_PATH)
    detection_model.load_state_dict(checkpoint['detection_model'])
    link_model.load_state_dict(checkpoint['link_model'])
    se_model.load_state_dict(checkpoint['se_model'])

    detection_model.eval()
    link_model.eval()
    se_model.eval()

    # Tracker
    tracker = TrackerJoint(link_model, se_model, cfg)

    result_root = "output2/results"
    result_sha = "experiment_joint"
    os.makedirs(os.path.join(result_root, result_sha, "val"), exist_ok=True)

    all_pred_tracks = []

    for sequence_id in tqdm(sequence_ids, desc="Evaluating Sequences"):
        pred_tracks = []

        calib = Calibration(os.path.join(cfg.TRAINING_DIR, "calib", f"{sequence_id:06d}.txt"))

        for frame_idx in range(0, 9999):  # Large upper limit
            try:
                sample = dataset.get_sample_dict(sequence_id * 10000 + frame_idx)
            except Exception:
                break  # No more frames

            img_tensor = torch.from_numpy(sample['img']).permute(2, 0, 1).float().unsqueeze(0).to(device)
            lidar_tensor = torch.from_numpy(sample['pts_input']).float().unsqueeze(0).to(device)
            xy_tensor = torch.from_numpy(sample['pts_xy']).float().unsqueeze(0).to(device)

            with torch.no_grad():
                inputs = {"img": img_tensor, "pts_input": lidar_tensor, "pts_xy": xy_tensor}
                outputs = detection_model(inputs)

            # boxes_3d = outputs['rois'].detach().cpu().numpy()[0]
            # scores = outputs['roi_scores_raw'].detach().cpu().numpy()[0]
            # features = outputs['rcnn_feat'][0].permute(1, 0).detach().cpu()
            # if features.shape[0] < 2:
            #     continue
            # print(f"[DEBUG] Frame {frame_idx}: boxes_3d={boxes_3d.shape}, scores={scores.shape}, features={features.shape}")

            boxes_3d = outputs['rois'].detach().cpu().numpy()[0]
            scores = outputs['roi_scores_raw'].detach().cpu().numpy()[0]
            #features = outputs['rcnn_feat'][0].permute(1, 0).detach().cpu()
            features_raw = outputs['rcnn_feat']  # [1, 512, N] expected
            if features_raw.is_sparse:
                features_raw = features_raw.to_dense()

            if features_raw.dim() != 3:
                raise ValueError(f"Unexpected rcnn_feat shape: {features_raw.shape}")

            features = features_raw.squeeze(0).permute(1, 0).detach().cpu()  # [N, 512]


            # Apply confidence threshold
            conf_thresh = 0.3
            valid_mask = scores >= conf_thresh

            boxes_3d = boxes_3d[valid_mask]
            scores = scores[valid_mask]
            features = features[valid_mask, :]  # Important: select rows


            if len(scores) == 0:
                continue

            print(f"[DEBUG] Frame {frame_idx}: boxes_3d={boxes_3d.shape}, scores={scores.shape}, features={features.shape}")


            #print(f"[DEBUG] Frame {frame_idx}: boxes_3d={boxes_3d.shape}, scores={scores.shape}, features={features.shape}")
            tracked = tracker.update(frame_idx, boxes_3d, scores, features)
            print(f"[DEBUG] Frame {frame_idx} — Tracked objects: {len(tracked)}")

            pred_tracks.extend(tracked)

        # Save per sequence
        pred_txt = os.path.join(result_root, result_sha, "val", f"{sequence_id:04d}.txt")
        with open(pred_txt, 'w') as f:
            for track_id, frame_id, box, score in pred_tracks:
                f.write(f"{frame_id} {track_id} Car 0 0 -10 0 0 50 50 "
                        f"{box[3]:.2f} {box[4]:.2f} {box[5]:.2f} "
                        f"{box[0]:.2f} {box[1]:.2f} {box[2]:.2f} {box[6]:.2f} {score:.2f}\n")

        all_pred_tracks.extend(pred_tracks)

    print("\nEvaluating metrics with KITTI official evaluator...")
    gt_path = cfg.TRAINING_DIR
    evaluate_tracking(result_sha, result_root, "val", gt_path, logger=None)

if __name__ == "__main__":
    run_joint_eval(sequence_ids=list(range(21)))  # Evaluate all 21 sequences
