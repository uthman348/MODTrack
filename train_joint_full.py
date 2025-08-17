import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from jmodt.config import cfg
from jmodt.detection.datasets.kitti_dataset import KittiDataset
from jmodt.detection.modeling.point_rcnn import PointRCNN
from update.Link_SEModels import LinkModel, StartEndModel
from jmodt.utils.train_utils import save_checkpoint, setup_logger, compute_loss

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
    challenge='tracking',
    mode='TRAIN',
    logger=logger
)

train_loader = DataLoader(
    train_dataset,
    batch_size=cfg.BATCH_SIZE,
    shuffle=True,
    num_workers=4,
    collate_fn=train_dataset.collate_batch
)

# ------------------- Models -------------------
detection_model = PointRCNN(num_classes=2, use_xyz=True, mode='TRAIN').to(device)
link_model = LinkModel(feat_dim=512).to(device)
se_model = StartEndModel(feat_dim=512).to(device)

# ------------------- Optimizers -------------------
optimizer_det = optim.Adam(detection_model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
optimizer_link = optim.Adam(link_model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
optimizer_se = optim.Adam(se_model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)

lr_scheduler_det = optim.lr_scheduler.StepLR(optimizer_det, step_size=cfg.LR_DECAY_STEP, gamma=cfg.LR_DECAY_GAMMA)
lr_scheduler_link = optim.lr_scheduler.StepLR(optimizer_link, step_size=cfg.LR_DECAY_STEP, gamma=cfg.LR_DECAY_GAMMA)
lr_scheduler_se = optim.lr_scheduler.StepLR(optimizer_se, step_size=cfg.LR_DECAY_STEP, gamma=cfg.LR_DECAY_GAMMA)

# ------------------- Training -------------------
num_epochs = cfg.NUM_EPOCHS

for epoch in range(num_epochs):
    detection_model.train()
    link_model.train()
    se_model.train()

    running_loss = 0.0
    pbar = tqdm(train_loader, desc=f"[Epoch {epoch+1}/{num_epochs}]")

    for batch in pbar:
        img = torch.from_numpy(batch['img']).permute(0, 3, 1, 2).float().to(device)
        pts_input = torch.from_numpy(batch['pts_input']).float().to(device)
        pts_xy = torch.from_numpy(batch['pts_xy']).float().to(device)
        gt_boxes3d = torch.from_numpy(batch['gt_boxes3d']).float().to(device)

        optimizer_det.zero_grad()
        optimizer_link.zero_grad()
        optimizer_se.zero_grad()

        inputs = {
            "img": img,
            "pts_input": pts_input,
            "pts_xy": pts_xy,
            "gt_boxes3d": gt_boxes3d,
            "gt_tids": torch.from_numpy(batch['gt_tids']).long().to(device)
        }

        outputs = detection_model(inputs)

        loss = compute_loss(outputs, gt_boxes3d, link_model, se_model)
        loss.backward()

        optimizer_det.step()
        optimizer_link.step()
        optimizer_se.step()

        running_loss += loss.item()
        pbar.set_postfix(loss=loss.item())

    logger.info(f"Epoch {epoch+1}/{num_epochs} | Loss: {running_loss/len(train_loader):.4f}")

    lr_scheduler_det.step()
    lr_scheduler_link.step()
    lr_scheduler_se.step()

    save_checkpoint(
        {
            'epoch': epoch + 1,
            'detection_model': detection_model.state_dict(),
            'link_model': link_model.state_dict(),
            'se_model': se_model.state_dict(),
            'optimizer_det': optimizer_det.state_dict(),
            'optimizer_link': optimizer_link.state_dict(),
            'optimizer_se': optimizer_se.state_dict()
        },
        save_path=os.path.join(cfg.MODEL_CKPT_DIR, f"checkpoint_epoch_{epoch+1}.pth")
    )
