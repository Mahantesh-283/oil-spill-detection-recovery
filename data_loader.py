import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset, ConcatDataset

class OilSpillDataset(Dataset):
    def __init__(self, sat_dir, mask_dir, target_size=(256, 256)):
        self.sat_dir = sat_dir
        self.mask_dir = mask_dir
        self.target_size = target_size
        # Filter for only satellite images to avoid hidden files
        self.img_names = sorted([f for f in os.listdir(sat_dir) if f.endswith('_sat.jpg')])

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, idx):
        img_name = self.img_names[idx]
        img_path = os.path.join(self.sat_dir, img_name)
        
        # MAPPING: Converts '10777_sat.jpg' -> '10777_mask.png'
        mask_name = img_name.replace('_sat.jpg', '_mask.png')
        mask_path = os.path.join(self.mask_dir, mask_name)

        image = cv2.imread(img_path)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if image is None or mask is None:
            raise FileNotFoundError(f"Error loading pair: {img_path} or {mask_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, self.target_size).astype(np.float32) / 255.0
        mask = cv2.resize(mask, self.target_size).astype(np.float32) / 255.0
        mask = (mask > 0.5).astype(np.float32)

        return torch.from_numpy(image).permute(2, 0, 1), torch.from_numpy(mask).unsqueeze(0)

def get_combined_loader(batch_size=16):
    p1 = OilSpillDataset(r"E:/oil spill1/organized_train/palsar/sat", r"E:/oil spill1/organized_train/palsar/mask")
    s1 = OilSpillDataset(r"E:/oil spill1/organized_train/sentinel/sat", r"E:/oil spill1/organized_train/sentinel/mask")
    return ConcatDataset([p1, s1])