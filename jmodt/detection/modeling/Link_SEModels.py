import torch
import torch.nn as nn
import torch.nn.functional as F

class LinkModel(nn.Module):
    """
    Model to predict linking scores between consecutive frames.
    """

    def __init__(self, feat_dim=512):
        super(LinkModel, self).__init__()
        self.link_layer = nn.Sequential(
            nn.Conv1d(feat_dim, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 1, 1)
        )

    def forward(self, x):
        """
        x: (N, feat_dim, 1)
        """
        assert x.dim() == 3, f"Expected 3D input, got {x.shape}"
        return self.link_layer(x).squeeze(-1)  # Output: (N,)

class StartEndModel(nn.Module):
    """
    Model to predict if a detection is a start or end of a trajectory.
    """

    def __init__(self, feat_dim=512):
        super(StartEndModel, self).__init__()
        self.fc_layers = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 1)
        )

    def forward(self, x):
        """
        x: (N, feat_dim)
        """
        assert x.dim() == 2, f"Expected 2D input, got {x.shape}"
        return self.fc_layers(x).squeeze(-1)  # Output: (N,)
