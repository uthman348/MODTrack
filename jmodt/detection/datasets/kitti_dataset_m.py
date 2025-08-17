import os
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import logging

from jmodt.config import cfg
from jmodt.utils import calibration, kitti_utils

class KittiDataset(Dataset):
    def __init__(self, root_dir, npoints=16384, split='train', classes='Car', mode='TRAIN', logger=None,
                 challenge='tracking', fixed_img_size=(384, 1280)):
        self.split = split
        self.challenge = challenge
        self.fixed_img_size = fixed_img_size
        self.mode = mode
        self.npoints = npoints

        if logger is None:
            logger = logging.getLogger("KittiDataset")
            logging.basicConfig(level=logging.INFO)
        self.logger = logger

        is_test = self.split == 'test'

        if challenge == 'detection':
            data_dir = os.path.join(root_dir, 'object', 'testing' if is_test else 'training')
            split_file = os.path.join(root_dir, 'object', 'ImageSets', split + '.txt')
            self.image_idx_list = [x.strip() for x in open(split_file).readlines()]
        else:
            data_dir = os.path.join(root_dir, 'tracking_object', 'testing' if is_test else 'training')
            split_file = os.path.join(root_dir, 'tracking_object', 'ImageSets', split + '.txt')
            if self.mode == 'TRAIN':
                self.sample_pair_list = [x.split() for x in open(split_file).readlines()]
            else:
                self.image_idx_list = [x.strip() for x in open(split_file).readlines()]

        self.image_dir = os.path.join(data_dir, 'image_2')
        self.lidar_dir = os.path.join(data_dir, 'velodyne')
        self.calib_dir = os.path.join(data_dir, 'calib')
        self.label_dir = os.path.join(data_dir, 'label_2')

        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]

        if classes == 'Car':
            self.classes = ('Background', 'Car')
        elif classes == 'People':
            self.classes = ('Background', 'Pedestrian', 'Cyclist')
        elif classes == 'Pedestrian':
            self.classes = ('Background', 'Pedestrian')
        elif classes == 'Cyclist':
            self.classes = ('Background', 'Cyclist')
        else:
            raise ValueError(f"Invalid class {classes}")

        self.num_class = len(self.classes)

        if cfg.RPN.ENABLED:
            if self.challenge == 'detection':
                if self.mode == 'TRAIN':
                    self.logger.info(f'Loading {self.mode} samples from {self.label_dir}...')
                    self.sample_id_list = []
                    for idx in range(len(self.image_idx_list)):
                        sample_id = int(self.image_idx_list[idx])
                        obj_list = self.filtrate_objects(self.get_label(sample_id))
                        if len(obj_list) != 0:
                            self.sample_id_list.append(sample_id)
                    self.logger.info(f'Done filtering: {len(self.sample_id_list)} / {len(self.image_idx_list)}')
                else:
                    self.sample_id_list = [int(sample_id) for sample_id in self.image_idx_list]
            else:
                if self.mode == 'TRAIN':
                    self.logger.info(f'Loading {self.mode} samples from {self.label_dir}...')
                    self.sample_pair_id_list = []
                    for idx in range(len(self.sample_pair_list)):
                        prev_sample_id, next_sample_id = self.sample_pair_list[idx]
                        prev_sample_id = int(prev_sample_id)
                        next_sample_id = int(next_sample_id)
                        prev_obj_list = self.filtrate_objects(self.get_label(prev_sample_id))
                        next_obj_list = self.filtrate_objects(self.get_label(next_sample_id))
                        if len(prev_obj_list) > 0 and len(next_obj_list) > 0:
                            self.sample_pair_id_list.append((prev_sample_id, next_sample_id))
                    self.logger.info(f'Done filtering: {len(self.sample_pair_id_list)} / {len(self.sample_pair_list)}')
                else:
                    self.sample_id_list = [int(sample_id) for sample_id in self.image_idx_list]
        elif cfg.RCNN.ENABLED:
            if self.challenge == 'detection' or self.mode != 'TRAIN':
                self.sample_id_list = [int(sample_id) for sample_id in self.image_idx_list]
            else:
                self.sample_pair_id_list = [(int(x1), int(x2)) for x1, x2 in self.sample_pair_list]

    def get_label(self, idx):
        label_file = os.path.join(self.label_dir, '%06d.txt' % idx)
        assert os.path.exists(label_file), f'Label file {label_file} missing!'
        return kitti_utils.get_objects_from_label(label_file)

    def filtrate_objects(self, obj_list):
        type_whitelist = self.classes
        valid_obj_list = []
        for obj in obj_list:
            if obj.cls_type not in type_whitelist:
                continue
            valid_obj_list.append(obj)
        return valid_obj_list

    def __len__(self):
        if self.challenge == 'detection' or self.mode != 'TRAIN':
            return len(self.sample_id_list)
        else:
            return len(self.sample_pair_id_list)

    def __getitem__(self, index):
        # I can leave __getitem__ as it is if no special fixing is needed.
        raise NotImplementedError("You should implement __getitem__ based on your sampling needs.")

