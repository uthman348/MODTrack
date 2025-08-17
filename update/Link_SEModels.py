# import torch
# import torch.nn as nn
# import torch.nn.functional as F


# class LinkModel(nn.Module):
#     def __init__(self, feat_dim=512):
#         super(LinkModel, self).__init__()
#         self.link_layer = nn.Sequential(
#             nn.Conv1d(feat_dim, 128, 1),
#             nn.BatchNorm1d(128),
#             nn.ReLU(inplace=True),
#             nn.Conv1d(128, 1, 1)
#         )

#     def forward(self, x):
#         # x: (N, feat_dim, 1)
#         assert x.dim() == 3, f"Expected 3D input, got {x.shape}"
#         return self.link_layer(x).squeeze(-1)  # Output: (N, 1)


# class StartEndModel(nn.Module):
#     def __init__(self, feat_dim=512):
#         super(StartEndModel, self).__init__()
#         self.fc_layers = nn.Sequential(
#             nn.Linear(feat_dim, 256),
#             nn.ReLU(inplace=True),
#             nn.Dropout(0.1),  # Optional regularization
#             nn.Linear(256, 1)
#         )

#     def forward(self, x):
#         # x: (N, feat_dim)
#         assert x.dim() == 2, f"Expected 2D input, got {x.shape}"
#         return self.fc_layers(x).squeeze(-1)  # Output: (N,)


# import torch
# import torch.nn as nn
# import torch.nn.functional as F


# class LinkModel(nn.Module):
#     def __init__(self, feat_dim=512):
#         super(LinkModel, self).__init__()
#         self.link_layer = nn.Sequential(
#             nn.Conv1d(feat_dim, 128, 1),
#             nn.BatchNorm1d(128),
#             nn.ReLU(inplace=True),
#             nn.Conv1d(128, 1, 1)
#         )

#     def forward(self, x):
#         # x: (N, feat_dim, 1)
#         assert x.dim() == 3, f"Expected 3D input, got {x.shape}"
#         return self.link_layer(x).squeeze(-1)  # Output: (N, 1)


# class StartEndModel(nn.Module):
#     def __init__(self, feat_dim=512):
#         super(StartEndModel, self).__init__()
#         self.fc_layers = nn.Sequential(
#             nn.Linear(feat_dim, 256),
#             nn.ReLU(inplace=True),
#             nn.Dropout(0.1),  # Optional regularization
#             nn.Linear(256, 1)
#         )

#     def forward(self, x):
#         # Accepts either 2D or 3D inputs
#         if x.dim() == 3 and x.shape[-1] == 1:
#             x = x.squeeze(-1)
#         assert x.dim() == 2, f"Expected 2D input, got {x.shape}"
#         return self.fc_layers(x).squeeze(-1)  # Output: (N,)


import torch
import torch.nn as nn
import torch.nn.functional as F

class LinkModel(nn.Module):
    def __init__(self, feat_dim=512):
        super(LinkModel, self).__init__()
        self.link_layer = nn.Sequential(
            nn.Conv1d(feat_dim, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 1, 1)
        )

    def forward(self, x):
        assert x.dim() == 3, f"Expected 3D input, got {x.shape}"
        out = self.link_layer(x).squeeze(1)  # (N, K) output
        return out

class StartEndModel(nn.Module):
    def __init__(self, feat_dim=512):
        super(StartEndModel, self).__init__()
        self.fc_layers = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(256, 1)
        )

    def forward(self, x):
        assert x.dim() == 2, f"Expected 2D input, got {x.shape}"
        return self.fc_layers(x).squeeze(-1)
