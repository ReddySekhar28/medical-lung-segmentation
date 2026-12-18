"""
PyTorch Dataset and Augmentation Pipeline for Chest Radiographs.
Implements deterministic patient-level loading, synchronized geometric augmentations,
and grayscale normalization using Torchvision and OpenCV.
"""
import os
import random
import numpy as np
import pandas as pd
import cv2
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF

class LungDataset(Dataset):
    """
    Dataset loader for Chest X-Ray lung segmentation.
    Reads image and mask paths from a CSV split.
    """
    def __init__(self, csv_file, is_train=False, img_size=(256, 256)):
        self.df = pd.read_csv(csv_file)
        self.is_train = is_train
        self.img_size = img_size

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row["image_path"]
        mask_path = row["mask_path"]

        # Load as grayscale
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            raise FileNotFoundError(f"Image not found at {img_path}")
        if mask is None:
            raise FileNotFoundError(f"Mask not found at {mask_path}")

        # Resize
        if img.shape != self.img_size:
            img = cv2.resize(img, self.img_size, interpolation=cv2.INTER_AREA)
        if mask.shape != self.img_size:
            mask = cv2.resize(mask, self.img_size, interpolation=cv2.INTER_NEAREST)

        # Ensure strict binary mask {0, 1}
        mask = (mask > 127).astype(np.float32)

        # Min-max intensity scaling to [0, 1]
        img = img.astype(np.float32) / 255.0

        # Convert to torch tensors: shape (1, H, W)
        img_t = torch.from_numpy(img).unsqueeze(0)
        mask_t = torch.from_numpy(mask).unsqueeze(0)

        # Synchronized geometric augmentations during training
        if self.is_train:
            # 1. Random horizontal flip (p=0.5)
            if random.random() > 0.5:
                img_t = TF.hflip(img_t)
                mask_t = TF.hflip(mask_t)

            # 2. Random rotation (+/- 10 degrees)
            angle = random.uniform(-10.0, 10.0)
            img_t = TF.rotate(img_t, angle, interpolation=TF.InterpolationMode.BILINEAR)
            mask_t = TF.rotate(mask_t, angle, interpolation=TF.InterpolationMode.NEAREST)

            # 3. Random affine scaling (0.9 to 1.1)
            scale = random.uniform(0.9, 1.1)
            img_t = TF.affine(img_t, angle=0, translate=[0, 0], scale=scale, shear=0,
                              interpolation=TF.InterpolationMode.BILINEAR)
            mask_t = TF.affine(mask_t, angle=0, translate=[0, 0], scale=scale, shear=0,
                               interpolation=TF.InterpolationMode.NEAREST)

            # 4. Intensity jitter (applied to image only)
            brightness_factor = random.uniform(0.9, 1.1)
            contrast_factor = random.uniform(0.9, 1.1)
            img_t = TF.adjust_brightness(img_t, brightness_factor)
            img_t = TF.adjust_contrast(img_t, contrast_factor)
            img_t = torch.clamp(img_t, 0.0, 1.0)

        # Standard Z-score normalization per image: (x - mean) / (std + eps)
        mean = img_t.mean()
        std = img_t.std()
        img_t = (img_t - mean) / (std + 1e-8)

        # Return dict
        return {
            "image": img_t,
            "mask": mask_t,
            "patient_id": str(row.get("patient_id", f"idx_{idx}")),
            "source": str(row.get("source", "unknown"))
        }


class JSRTDataset(Dataset):
    """
    External JSRT dataset using generated bilateral PFS masks.
    Masks are expected to contain pixel values 0 and 255.
    Uses the same image normalization as LungDataset.
    """

    def __init__(self, csv_file, img_size=(256, 256)):
        self.df = pd.read_csv(csv_file)
        self.img_size = img_size

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        img_path = row["image_path"]
        mask_path = row["mask_path"]

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            raise FileNotFoundError(f"Image not found: {img_path}")

        if mask is None:
            raise FileNotFoundError(f"Mask not found: {mask_path}")

        if img.shape != self.img_size:
            img = cv2.resize(
                img, self.img_size,
                interpolation=cv2.INTER_AREA
            )

        if mask.shape != self.img_size:
            mask = cv2.resize(
                mask, self.img_size,
                interpolation=cv2.INTER_NEAREST
            )

        # Generated bilateral masks: {0, 255}
        unique_values = np.unique(mask)
        if not set(unique_values.tolist()).issubset({0, 255}):
            raise ValueError(
                f"Unexpected mask values for {row['patient_id']}: "
                f"{unique_values}"
            )

        mask = (mask > 127).astype(np.float32)

        img = img.astype(np.float32) / 255.0

        img_t = torch.from_numpy(img).unsqueeze(0)
        mask_t = torch.from_numpy(mask).unsqueeze(0)

        # Same per-image Z-score normalization as LungDataset.
        mean = img_t.mean()
        std = img_t.std()
        img_t = (img_t - mean) / (std + 1e-8)

        return {
            "image": img_t,
            "mask": mask_t,
            "patient_id": str(row["patient_id"]),
            "source": "JSRT"
        }
