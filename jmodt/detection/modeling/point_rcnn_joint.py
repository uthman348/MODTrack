# jmodt/detection/modeling/point_rcnn_joint.py

import torch
import torch.nn as nn

from jmodt.config import cfg
from jmodt.detection.modeling.rcnn import RCNN
from jmodt.detection.modeling.rpn import RPN
from jmodt.detection.modeling.Link_SEModels import LinkModel, StartEndModel

class PointRCNNJoint(nn.Module):
    def __init__(self, num_classes=2, use_xyz=True, mode='TRAIN'):
        super().__init__()
        self.mode = mode
        assert cfg.RPN.ENABLED or cfg.RCNN.ENABLED

        if cfg.RPN.ENABLED:
            self.rpn = RPN(use_xyz=use_xyz, mode=mode)

        if cfg.RCNN.ENABLED:
            rcnn_input_channels = 128  # channels of RPN backbone features
            self.rcnn_net = RCNN(num_classes=num_classes, input_channels=rcnn_input_channels,
                                 use_xyz=use_xyz, mode=mode)

        # Initialize Linking Models
        self.link_model = LinkModel()
        self.se_model = StartEndModel()

    def forward(self, input_data):
        output = {}

        if cfg.RPN.ENABLED:
            # RPN forward
            with torch.set_grad_enabled((not cfg.RPN.FIXED) and self.training):
                if cfg.RPN.FIXED:
                    self.rpn.eval()

                rpn_output = self.rpn(input_data)
                output.update(rpn_output)

                backbone_xyz = rpn_output['backbone_xyz']
                backbone_features = rpn_output['backbone_features']

            # RCNN forward
            if cfg.RCNN.ENABLED:
                with torch.no_grad():
                    rpn_cls = rpn_output['rpn_cls']
                    rpn_reg = rpn_output['rpn_reg']

                    rpn_scores_raw = rpn_cls[:, :, 0]
                    rpn_scores_norm = torch.sigmoid(rpn_scores_raw)
                    seg_mask = (rpn_scores_norm > cfg.RPN.SCORE_THRESH).float()
                    pts_depth = torch.norm(backbone_xyz, p=2, dim=2)

                    rois, roi_scores_raw = self.rpn.proposal_layer(rpn_scores_raw, rpn_reg, backbone_xyz)

                    output['rois'] = rois
                    output['roi_scores_raw'] = roi_scores_raw
                    output['seg_result'] = seg_mask

                rcnn_input_info = {
                    'rpn_xyz': backbone_xyz,
                    'rpn_features': backbone_features.permute(0, 2, 1),  # (B, C, N)
                    'seg_mask': seg_mask,
                    'roi_boxes3d': rois,
                    'pts_depth': pts_depth
                }
                if self.mode == 'TRAIN':
                    rcnn_input_info['gt_boxes3d'] = input_data['gt_boxes3d']
                    rcnn_input_info['gt_tids'] = input_data['gt_tids']

                rcnn_output = self.rcnn_net(rcnn_input_info)
                output.update(rcnn_output)

            # Also compute features for tracking (Link and SE models)
            output['tracking_features'] = backbone_features  # (B, C, N)

        elif cfg.RCNN.ENABLED:
            output = self.rcnn_net(input_data)
        else:
            raise NotImplementedError

        return output

