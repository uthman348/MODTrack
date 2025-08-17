# import os
# import torch
# import torch.optim as optim
# from torch.utils.data import DataLoader
# from tqdm import tqdm

# from jmodt.config import cfg
# from jmodt.detection.datasets.kitti_dataset import KittiDataset
# from jmodt.detection.modeling.point_rcnn import PointRCNN
# from jmodt.utils.train_utils import save_checkpoint, setup_logger
# from jmodt.utils.train_utils import compute_loss

# from update.Link_SEModels import LinkModel, StartEndModel

# # ------------------- Configuration -------------------
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# cfg.DATA_ROOT = "/home/umusa/JMODT/data"
# cfg.TRAINING_DIR = os.path.join(cfg.DATA_ROOT, "tracking_object", "training")
# cfg.TESTING_DIR = os.path.join(cfg.DATA_ROOT, "tracking_object", "testing")
# cfg.MODEL_CKPT_DIR = "output2/ckpt"

# os.makedirs(cfg.MODEL_CKPT_DIR, exist_ok=True)

# logger = setup_logger()

# # ------------------- Dataset -------------------
# train_dataset = KittiDataset(
#     root_dir=cfg.DATA_ROOT,
#     split='train',
#     challenge='tracking',
#     mode='TRAIN',
#     logger=logger
# )
# train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True, num_workers=4)

# # ------------------- Models -------------------
# detection_model = PointRCNN(num_classes=2, use_xyz=True, mode='TRAIN').to(device)
# link_model = LinkModel(feat_dim=512).to(device)
# se_model = StartEndModel(feat_dim=512).to(device)

# # ------------------- Optimizers -------------------
# optimizer_det = optim.Adam(detection_model.parameters(), lr=0.001)
# optimizer_link = optim.Adam(link_model.parameters(), lr=0.001)
# optimizer_se = optim.Adam(se_model.parameters(), lr=0.001)

# # ------------------- Training -------------------
# num_epochs = 50

# for epoch in range(num_epochs):
#     detection_model.train()
#     link_model.train()
#     se_model.train()

#     pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
    
#     for batch in pbar:
#         img = batch['img'].permute(0, 3, 1, 2).float().to(device)
#         pts_input = batch['pts_input'].float().to(device)
#         pts_xy = batch['pts_xy'].float().to(device)
#         gt_boxes3d = batch['gt_boxes3d'].squeeze(0).to(device)

#         optimizer_det.zero_grad()
#         optimizer_link.zero_grad()
#         optimizer_se.zero_grad()

#         inputs = {
#             "img": img,
#             "pts_input": pts_input,
#             "pts_xy": pts_xy
#         }
        
#         outputs = detection_model(inputs)

#         # Compute the detection loss
#         loss = compute_loss(outputs, gt_boxes3d, link_model, se_model)
        
#         loss.backward()
        
#         optimizer_det.step()
#         optimizer_link.step()
#         optimizer_se.step()

#         pbar.set_postfix(loss=loss.item())

#     # Save checkpoint after each epoch
#     save_checkpoint(
#         {
#             'epoch': epoch + 1,
#             'detection_model': detection_model.state_dict(),
#             'link_model': link_model.state_dict(),
#             'se_model': se_model.state_dict(),
#             'optimizer_det': optimizer_det.state_dict(),
#             'optimizer_link': optimizer_link.state_dict(),
#             'optimizer_se': optimizer_se.state_dict()
#         },
#         save_path=os.path.join(cfg.MODEL_CKPT_DIR, f"checkpoint_epoch_{epoch+1}.pth")
#     )


# 

# train_joint.py

import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from jmodt.config import cfg
from jmodt.detection.datasets.kitti_dataset import KittiDataset
from jmodt.detection.modeling.point_rcnn import PointRCNN
from jmodt.utils.train_utils import save_checkpoint, setup_logger, compute_detection_loss_only

# ------------------- Configuration -------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

cfg.DATA_ROOT = "/home/umusa/JMODT/data"
cfg.TRAINING_DIR = os.path.join(cfg.DATA_ROOT, "tracking_object", "training")
cfg.TESTING_DIR = os.path.join(cfg.DATA_ROOT, "tracking_object", "testing")
cfg.MODEL_CKPT_DIR = "output2/ckpt"

os.makedirs(cfg.MODEL_CKPT_DIR, exist_ok=True)

logger = setup_logger()

# ------------------- Dataset -------------------
train_dataset = KittiDataset(
    root_dir=cfg.DATA_ROOT,
    split='train',
    challenge='tracking',  # <-- tracking mode
    mode='TRAIN',
    logger=logger
)

train_loader = DataLoader(
    train_dataset,
    batch_size=cfg.BATCH_SIZE, 
    shuffle=True, 
    num_workers=4, 
    collate_fn=train_dataset.collate_batch  # critical to merge pairs
)

# ------------------- Model -------------------
detection_model = PointRCNN(num_classes=2, use_xyz=True, mode='TRAIN').to(device)

# ------------------- Optimizer & Scheduler -------------------
if cfg.OPTIMIZER.lower() == 'adam':
    optimizer = optim.Adam(detection_model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
elif cfg.OPTIMIZER.lower() == 'sgd':
    optimizer = optim.SGD(detection_model.parameters(), lr=cfg.LR, momentum=0.9, weight_decay=cfg.WEIGHT_DECAY)
else:
    raise ValueError("Unsupported optimizer selected in config.")

lr_scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=cfg.LR_DECAY_STEP, gamma=cfg.LR_DECAY_GAMMA)

# ------------------- Training Loop -------------------
num_epochs = cfg.NUM_EPOCHS

for epoch in range(num_epochs):
    detection_model.train()
    running_loss = 0.0

    pbar = tqdm(train_loader, desc=f"[Epoch {epoch+1}/{num_epochs}]")

    for batch in pbar:
        img = batch['img'].permute(0, 3, 1, 2).float().to(device)
        pts_input = batch['pts_input'].float().to(device)
        pts_xy = batch['pts_xy'].float().to(device)
        gt_boxes3d = batch['gt_boxes3d'].to(device)  # (B, M, 7)

        optimizer.zero_grad()

        inputs = {
            "img": img,
            "pts_input": pts_input,
            "pts_xy": pts_xy,
            "gt_boxes3d": gt_boxes3d
        }

        outputs = detection_model(inputs)

        loss = compute_detection_loss_only(outputs, gt_boxes3d)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        pbar.set_postfix({"loss": loss.item()})

    avg_loss = running_loss / len(train_loader)
    logger.info(f"Epoch {epoch+1}/{num_epochs} | Loss: {avg_loss:.4f}")

    # Update LR scheduler
    lr_scheduler.step()

    # Save checkpoint
    save_checkpoint(
        {
            'epoch': epoch + 1,
            'detection_model': detection_model.state_dict(),
            'optimizer': optimizer.state_dict()
        },
        save_path=os.path.join(cfg.MODEL_CKPT_DIR, f"checkpoint_epoch_{epoch+1}.pth")
    )


