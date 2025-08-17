# jmodt/tracking/tracker_joint.py

import torch
import numpy as np
from jmodt.tracking.data_association import ortools_solve


class TrackerJoint:
    def __init__(self, link_model, se_model, cfg):
        self.link_model = link_model
        self.se_model = se_model
        self.cfg = cfg

        self.tracks = {}  # {track_id: last_feature}
        self.next_track_id = 0

    def update(self, frame_id, det_boxes, det_scores, det_features):
        """
        Update the tracker with new frame detections.
        Args:
            frame_id: int
            det_boxes: (N, 7) np.ndarray
            det_scores: (N,) np.ndarray
            det_features: (N, 512) torch.Tensor
        """
        new_tracks = []

        if len(self.tracks) == 0:
            # Initialize new tracks
            for i in range(det_boxes.shape[0]):
                self.tracks[self.next_track_id] = det_features[i].detach().cpu()
                new_tracks.append((self.next_track_id, frame_id, det_boxes[i], det_scores[i]))
                self.next_track_id += 1
            return new_tracks

        # Build feature matrices
        track_ids = list(self.tracks.keys())
        track_features = torch.stack([self.tracks[tid] for tid in track_ids]).cuda()

        det_features = det_features.cuda()
        track_features = track_features.unsqueeze(2)  # (M, 512, 1)
        det_features = det_features.unsqueeze(2)      # (N, 512, 1)

        # Predict link scores
        link_logits = self.link_model(torch.cat([track_features, det_features.transpose(0, 1)], dim=2))
        link_scores = torch.sigmoid(link_logits.squeeze(1)).cpu().numpy()

        # Predict start/end scores
        start_logits = self.se_model(det_features.squeeze(2))
        end_logits = self.se_model(track_features.squeeze(2))

        start_scores = torch.sigmoid(start_logits).cpu().numpy()
        end_scores = torch.sigmoid(end_logits).cpu().numpy()

        # Solve MIP assignment
        matched, unmatched_dets, unmatched_tracks = ortools_solve(
            link_scores, start_scores, end_scores,
            self.cfg.TRACKING.LINK_THRESHOLD,
            self.cfg.TRACKING.START_END_THRESHOLD,
            self.cfg.TRACKING.MATCH_THRESHOLD
        )

        # Update matched tracks
        for track_idx, det_idx in matched:
            track_id = track_ids[track_idx]
            self.tracks[track_id] = det_features[det_idx].detach().cpu()
            new_tracks.append((track_id, frame_id, det_boxes[det_idx], det_scores[det_idx]))

        # Start new tracks
        for det_idx in unmatched_dets:
            self.tracks[self.next_track_id] = det_features[det_idx].detach().cpu()
            new_tracks.append((self.next_track_id, frame_id, det_boxes[det_idx], det_scores[det_idx]))
            self.next_track_id += 1

        # End tracks (optional: implement track death logic if needed)

        return new_tracks
