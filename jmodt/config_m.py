import os
from easydict import EasyDict as edict

cfg = edict()

# ==================== Directory Paths ==================== #
cfg.DATA_ROOT = "/home/umusa/JMODT/data"
cfg.TRAINING_DIR = os.path.join(cfg.DATA_ROOT, "tracking_object/training")
cfg.TESTING_DIR = os.path.join(cfg.DATA_ROOT, "tracking_object/testing")

# Pretrained Model Checkpoint
cfg.MODEL_CKPT_PATH = "output2/ckpt/checkpoint_epoch_50.pth"

# ==================== Training Hyperparameters ==================== #
cfg.BATCH_SIZE = 1
cfg.NUM_EPOCHS = 50
cfg.LR = 0.001
cfg.WEIGHT_DECAY = 0.0001
cfg.LR_DECAY_STEP = 30  # After how many epochs to decay LR
cfg.LR_DECAY_GAMMA = 0.1
cfg.OPTIMIZER = 'adam'  # options: 'adam', 'sgd'

# ==================== Point Cloud Preprocessing ==================== #
cfg.RPN = edict()
cfg.RPN.ENABLED = True
cfg.RPN.USE_INTENSITY = True
cfg.RPN.FIXED = False

cfg.RCNN = edict()
cfg.RCNN.ENABLED = True
cfg.RCNN.ROI_SAMPLE_JIT = True

cfg.INCLUDE_SIMILAR_TYPE = True
cfg.PC_REDUCE_BY_RANGE = True
cfg.PC_AREA_SCOPE = [[-40.0, 40.0], [-1.0, 3.0], [0.0, 70.4]]  # x, y, z limits (LiDAR range)

# ==================== Data Augmentation ==================== #
cfg.AUG_DATA = True
cfg.AUG_METHOD_LIST = ['rotation', 'scaling', 'flip']
cfg.AUG_METHOD_PROB = [1.0, 1.0, 0.5]  # Always rotate, scale, and flip sometimes
cfg.AUG_ROT_RANGE = 4.0  # maximum rotation range = +- 45 degrees

# ==================== General Setup ==================== #
cfg.SEED = 42
cfg.DEVICE = 'cuda'  # Set 'cuda' or 'cpu'

# ==================== Tracking Config ==================== #
cfg.TRACKING = edict()
cfg.TRACKING.LINK_THRESHOLD = 0.1
cfg.TRACKING.START_END_THRESHOLD = 0.1
cfg.TRACKING.MATCH_THRESHOLD = 0.1
cfg.TRACKING.T_MISS = 5
cfg.TRACKING.T_HIT = 3

