"""
COCO-Stuff dataset loader for ESC-Net.

ESC-Net:
    - Training dataset: COCO-Stuff
    - 171 semantic categories
    - Input image size: 336 x 336

Raw COCO-Stuff stuffthingmaps:
    valid raw IDs: sparse IDs in 0...181
    void/unlabeled: 255

This loader remaps those raw labels into:
    training IDs: 0...170
    ignore index: 255
"""

from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch

from PIL import Image
from torch.utils.data import Dataset

from datasets.coco_stuff_labels import (
    IGNORE_INDEX,
    NUM_CLASSES,
    remap_mask,
)


class COCOStuffDataset(Dataset):
    """
    COCO-Stuff semantic-segmentation dataset for ESC-Net.

    Parameters
    ----------
    image_dir : str or Path
        Directory containing RGB .jpg images.

    mask_dir : str or Path
        Directory containing semantic segmentation .png masks.

    transform : callable, optional
        Joint image + mask transform.

        Expected signature:
            image, mask = transform(image, mask)

    verify_files : bool
        Verify that every image has a corresponding mask.

    remap_labels : bool
        Convert raw COCO-Stuff IDs into contiguous
        ESC-Net training IDs 0...170.

    Returns
    -------
    dict
        {
            "image": Tensor [3,H,W],
            "mask": LongTensor [H,W],
            "image_id": str,
            "image_path": str,
            "mask_path": str,
        }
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

        # ---------------------------------------------------------
        # Verify directories
        # ---------------------------------------------------------

        if not self.image_dir.exists():
            raise FileNotFoundError(
                f"Image directory does not exist:\n"
                f"{self.image_dir}"
            )

        if not self.mask_dir.exists():
            raise FileNotFoundError(
                f"Mask directory does not exist:\n"
                f"{self.mask_dir}"
            )

        # ---------------------------------------------------------
        # Find images
        # ---------------------------------------------------------

        self.image_paths = sorted(
            self.image_dir.glob("*.jpg")
        )

        if len(self.image_paths) == 0:
            raise RuntimeError(
                f"No .jpg images found in:\n"
                f"{self.image_dir}"
            )

        # ---------------------------------------------------------
        # Build image-mask pairs
        # ---------------------------------------------------------

        self.samples = []

        missing_masks = []

        for image_path in self.image_paths:

            image_id = image_path.stem

            mask_path = (
                self.mask_dir /
                f"{image_id}.png"
            )

            if not mask_path.exists():

                if verify_files:
                    missing_masks.append(
                        mask_path
                    )

                continue

            self.samples.append(
                {
                    "image_id": image_id,
                    "image_path": image_path,
                    "mask_path": mask_path,
                }
            )

        # ---------------------------------------------------------
        # File consistency checks
        # ---------------------------------------------------------

        if verify_files and missing_masks:

            preview = "\n".join(
                str(path)
                for path in missing_masks[:10]
            )

            raise RuntimeError(
                f"Found {len(missing_masks)} images "
                f"without corresponding masks.\n\n"
                f"First missing masks:\n"
                f"{preview}"
            )

        if len(self.samples) == 0:
            raise RuntimeError(
                "No valid image/mask pairs were found."
            )

        print(
            f"[COCOStuffDataset] "
            f"Found {len(self.samples)} samples."
        )

        print(
            f"[COCOStuffDataset] "
            f"Label remapping: {self.remap_labels}"
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(
        self,
        index: int,
    ):

        sample_info = self.samples[index]

        image_path = sample_info["image_path"]
        mask_path = sample_info["mask_path"]
        image_id = sample_info["image_id"]

        # ---------------------------------------------------------
        # Load RGB image
        # ---------------------------------------------------------

        image = Image.open(
            image_path
        ).convert("RGB")

        # ---------------------------------------------------------
        # Load semantic mask.
        #
        # IMPORTANT:
        # Keep the original single-channel class IDs.
        # Never convert this mask to RGB.
        # ---------------------------------------------------------

        mask = Image.open(
            mask_path
        )

        # ---------------------------------------------------------
        # Joint transform
        #
        # This currently:
        #   image -> [3,336,336], float32, CLIP normalized
        #   mask  -> [336,336], int64
        # ---------------------------------------------------------

        if self.transform is not None:

            image, mask = self.transform(
                image,
                mask,
            )

        else:
            # Keep the dataset usable even without a transform.

            mask = np.asarray(mask)

            if mask.ndim != 2:
                raise ValueError(
                    "Expected single-channel semantic mask, "
                    f"got shape {mask.shape}"
                )

            mask = torch.from_numpy(
                mask.copy()
            ).long()

        # ---------------------------------------------------------
        # Raw COCO-Stuff IDs
        #
        #     sparse 0...181 / 255
        #
        #              ↓
        #
        # ESC-Net training IDs
        #
        #     contiguous 0...170 / 255
        # ---------------------------------------------------------

        if self.remap_labels:
            mask = remap_mask(mask)

        # ---------------------------------------------------------
        # Sanity checks
        # ---------------------------------------------------------

        if not isinstance(mask, torch.Tensor):
            raise TypeError(
                f"Expected mask Tensor, got {type(mask)}"
            )

        if mask.dtype != torch.int64:
            mask = mask.long()

        # Ignore void pixels when validating class IDs.
        valid_pixels = (
            mask != IGNORE_INDEX
        )

        if valid_pixels.any():

            valid_values = mask[
                valid_pixels
            ]

            min_id = valid_values.min().item()
            max_id = valid_values.max().item()

            if min_id < 0:
                raise ValueError(
                    f"Negative class ID found: {min_id}"
                )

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

    def get_sample_info(
        self,
        index: int,
    ):
        """
        Return paths/metadata without loading the sample.
        """

        return self.samples[index]