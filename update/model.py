import torch
import torch.nn as nn
from jmodt.detection.modeling.point_rcnn import PointRCNN

class JMODTModel(nn.Module):
    def __init__(self, cfg):
        super(JMODTModel, self).__init__()

        self.cfg = cfg
        self.model = PointRCNN(num_classes=cfg.NUM_CLASSES, use_xyz=True, mode="TEST")

    def load_weights(self, checkpoint_path):
        state_dict = torch.load(checkpoint_path)
        self.model.load_state_dict(state_dict)

    def forward(self, batch_input):
        """
        Args:
            batch_input: Dictionary containing point cloud, calibration, and image
        Returns:
            final_boxes: 3D bounding boxes
            proposal_features: shared features for tracking
        """
        with torch.no_grad():
            end_points = self.model(batch_input)

        final_boxes = end_points['final_boxes']  # 3D boxes
        proposal_features = end_points['proposal_features']  # For affinity

        return final_boxes, proposal_features
