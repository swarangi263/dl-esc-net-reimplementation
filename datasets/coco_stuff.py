"""
COCO-Stuff (ESC-Net's training set, 171 classes). The raw
stuffthingmaps IDs (sparse in 0..181, 255 = void) are remapped to
0..170, 255 = ignore.
"""

from pathlib import Path
from typing import Callable

from PIL import Image
from torch.utils.data import Dataset

from datasets.coco_stuff_labels import remap_mask


class COCOStuffDataset(Dataset):
    """
    .jpg images in image_dir, .png masks of the same name in mask_dir;
    fails if a mask is missing. transform(image, mask) -> (image, mask)
    tensors; raw mask IDs are then remapped to 0..170.

    Items: {"image" [3, H, W], "mask" [H, W] long, "image_id",
    "image_path", "mask_path"}.
    """

    def __init__(self, image_dir, mask_dir, transform: Callable):
        super().__init__()

        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.transform = transform

        for directory in (self.image_dir, self.mask_dir):
            if not directory.exists():
                raise FileNotFoundError(f"Directory does not exist:\n{directory}")

        image_paths = sorted(self.image_dir.glob("*.jpg"))

        if len(image_paths) == 0:
            raise RuntimeError(f"No .jpg images found in:\n{self.image_dir}")

        self.samples = [
            {
                "image_id": path.stem,
                "image_path": path,
                "mask_path": self.mask_dir / f"{path.stem}.png",
            }
            for path in image_paths
        ]

        missing = [s["mask_path"] for s in self.samples if not s["mask_path"].exists()]

        if missing:
            preview = "\n".join(str(path) for path in missing[:10])
            raise RuntimeError(
                f"Found {len(missing)} images without masks.\n\n"
                f"First missing masks:\n{preview}"
            )

        print(f"[COCOStuffDataset] Found {len(self.samples)} samples.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index: int):

        sample = self.samples[index]

        image = Image.open(sample["image_path"]).convert("RGB")

        # Single-channel class IDs: never convert to RGB.
        mask = Image.open(sample["mask_path"])

        image, mask = self.transform(image, mask)

        return {
            "image": image,
            "mask": remap_mask(mask),
            "image_id": sample["image_id"],
            "image_path": str(sample["image_path"]),
            "mask_path": str(sample["mask_path"]),
        }
