
import numpy as np
from collections import defaultdict
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import f1_score, recall_score

def iou(bbox1, bbox2):
    x1, y1, x2, y2 = bbox1
    x1g, y1g, x2g, y2g = bbox2

    xi1 = max(x1, x1g)
    yi1 = max(y1, y1g)
    xi2 = min(x2, x2g)
    yi2 = min(y2, y2g)

    inter_area = max(xi2 - xi1, 0) * max(yi2 - yi1, 0)
    bbox1_area = (x2 - x1) * (y2 - y1)
    bbox2_area = (x2g - x1g) * (y2g - y1g)
    union_area = bbox1_area + bbox2_area - inter_area

    return inter_area / union_area if union_area > 0 else 0

def compute_metrics(gt_tracks, pred_tracks, iou_threshold=0.5):
    mota_numerator = 0
    mota_denominator = 0
    motp_sum = 0
    motp_matches = 0
    matches_per_frame = []

    recall_list = []
    f1_list = []

    for frame_id in sorted(gt_tracks.keys()):
        gt = gt_tracks[frame_id]
        pred = pred_tracks.get(frame_id, [])
        
        if not gt:
            continue

        iou_matrix = np.zeros((len(gt), len(pred)))
        for i, g in enumerate(gt):
            for j, p in enumerate(pred):
                iou_matrix[i, j] = iou(g['bbox'], p['bbox'])

        row_ind, col_ind = linear_sum_assignment(-iou_matrix)
        matched_gt = set()
        matched_pred = set()
        frame_matches = 0
        frame_iou_sum = 0

        for i, j in zip(row_ind, col_ind):
            if iou_matrix[i, j] >= iou_threshold:
                matched_gt.add(i)
                matched_pred.add(j)
                frame_matches += 1
                frame_iou_sum += iou_matrix[i, j]

        false_negatives = len(gt) - len(matched_gt)
        false_positives = len(pred) - len(matched_pred)
        mota_numerator += false_negatives + false_positives
        mota_denominator += len(gt)
        motp_sum += frame_iou_sum
        motp_matches += frame_matches

        # For recall and F1 per frame
        y_true = [1] * len(gt)
        y_pred = [1 if j in matched_pred else 0 for j in range(len(pred))]
        recall_list.append(recall_score(y_true, y_pred, zero_division=0))
        f1_list.append(f1_score(y_true, y_pred, zero_division=0))
        matches_per_frame.append(frame_matches)

    mota = 1 - (mota_numerator / mota_denominator) if mota_denominator else 1
    motp = motp_sum / motp_matches if motp_matches else 0
    recall_avg = np.mean(recall_list)
    f1_avg = np.mean(f1_list)
    amota = mota * recall_avg
    amotp = motp * recall_avg

    print("✅ Tracking Metrics:")
    print(f"MOTA:  {mota:.4f}")
    print(f"MOTP:  {motp:.4f}")
    print(f"AMOTA: {amota:.4f}")
    print(f"AMOTP: {amotp:.4f}")
    print(f"Recall:{recall_avg:.4f}")
    print(f"F1:    {f1_avg:.4f}")

# Example usage
# You must populate gt_tracks and pred_tracks dicts with:
# gt_tracks[frame_id] = [{'id': id, 'bbox': [x1, y1, x2, y2]}]
# pred_tracks[frame_id] = [{'id': id, 'bbox': [x1, y1, x2, y2]}]
