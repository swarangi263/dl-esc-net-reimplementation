"""
COCO-Stuff (ESC-Net's training set, 171 classes). The raw
stuffthingmaps IDs (sparse in 0..181, 255 = void) are remapped to
0..170, 255 = ignore.
"""

from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch

from PIL import Image
from torch.utils.data import Dataset

from datasets.coco_stuff_labels import IGNORE_INDEX, NUM_CLASSES, remap_mask


class COCOStuffDataset(Dataset):
    """
    .jpg images in image_dir, .png masks of the same name in mask_dir.
    transform(image, mask) -> (image, mask); verify_files fails if a
    mask is missing; remap_labels maps raw IDs to 0..170.

    Items: {"image" [3, H, W], "mask" [H, W] long, "image_id",
    "image_path", "mask_path"}.
    """

    def __init__(
        self,
        image_dir,
        mask_dir,
        transform: Optional[Callable] = None,
        verify_files: bool = True,
        remap_labels: bool = True,
    ):
        super().__init__()

        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)

        self.transform = transform
        self.remap_labels = remap_labels

        if not self.image_dir.exists():
            raise FileNotFoundError(
                f"Image directory does not exist:\n{self.image_dir}"
            )

        if not self.mask_dir.exists():
            raise FileNotFoundError(
                f"Mask directory does not exist:\n{self.mask_dir}"
            )

        self.image_paths = sorted(self.image_dir.glob("*.jpg"))

        if len(self.image_paths) == 0:
            raise RuntimeError(f"No .jpg images found in:\n{self.image_dir}")

        self.samples = []

        missing_masks = []

        for image_path in self.image_paths:

            image_id = image_path.stem

            mask_path = self.mask_dir / f"{image_id}.png"

            if not mask_path.exists():

                if verify_files:
                    missing_masks.append(mask_path)

                continue

            self.samples.append(
                {
                    "image_id": image_id,
                    "image_path": image_path,
                    "mask_path": mask_path,
                }
            )

        if verify_files and missing_masks:

            preview = "\n".join(str(path) for path in missing_masks[:10])

            raise RuntimeError(
                f"Found {len(missing_masks)} images "
                f"without corresponding masks.\n\n"
                f"First missing masks:\n"
                f"{preview}"
            )

        if len(self.samples) == 0:
            raise RuntimeError("No valid image/mask pairs were found.")

        print(f"[COCOStuffDataset] Found {len(self.samples)} samples.")

        print(f"[COCOStuffDataset] Label remapping: {self.remap_labels}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index: int):

        sample_info = self.samples[index]

        image_path = sample_info["image_path"]
        mask_path = sample_info["mask_path"]
        image_id = sample_info["image_id"]

        image = Image.open(image_path).convert("RGB")

        # Single-channel class IDs: never convert to RGB.
        mask = Image.open(mask_path)

        if self.transform is not None:

            image, mask = self.transform(image, mask)

        else:
            mask = np.asarray(mask)

            if mask.ndim != 2:
                raise ValueError(
                    "Expected single-channel semantic mask, "
                    f"got shape {mask.shape}"
                )

            mask = torch.from_numpy(mask.copy()).long()

        if self.remap_labels:
            mask = remap_mask(mask)

        if not isinstance(mask, torch.Tensor):
            raise TypeError(f"Expected mask Tensor, got {type(mask)}")

        if mask.dtype != torch.int64:
            mask = mask.long()

        valid_pixels = mask != IGNORE_INDEX

        if valid_pixels.any():

            valid_values = mask[valid_pixels]

            min_id = valid_values.min().item()
            max_id = valid_values.max().item()

            if min_id < 0:
                raise ValueError(f"Negative class ID found: {min_id}")

            if max_id >= NUM_CLASSES:
                raise ValueError(
                    "Class ID outside ESC-Net class range. "
                    f"Observed max={max_id}, "
                    f"expected < {NUM_CLASSES}."
                )

        return {
            "image": image,
            "mask": mask,
            "image_id": image_id,
            "image_path": str(image_path),
            "mask_path": str(mask_path),
        }
