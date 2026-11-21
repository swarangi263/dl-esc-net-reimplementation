"""
DataLoader construction utilities for ESC-Net.

Provides reusable train/validation loaders for COCO-Stuff.

Expected output:
    train images: [B, 3, 336, 336]
    train masks:  [B, 336, 336]

Semantic labels:
    0 ... 170

Ignore index:
    255
"""

from torch.utils.data import DataLoader

from datasets.coco_stuff import COCOStuffDataset
from datasets.transforms import build_transform


def build_coco_stuff_dataset(
    image_dir,
    mask_dir,
    image_size=336,
    resize_mask=True,
    augment=False,
    crop_size=384,
):
    """
    Construct a COCO-Stuff dataset for ESC-Net.

    resize_mask=False keeps masks at their original resolution for
    mIoU evaluation (use batch size 1, sizes differ per image).
    augment=True: CAT-Seg training augmentation (datasets/transforms.py).
    """

    transform = build_transform(
        image_size=image_size,
        normalize=True,
        resize_mask=resize_mask,
        augment=augment,
        crop_size=crop_size,
    )

    dataset = COCOStuffDataset(
        image_dir=image_dir,
        mask_dir=mask_dir,
        transform=transform,
        verify_files=True,
        remap_labels=True,
    )

    return dataset


def build_dataloader(
    dataset,
    batch_size,
    num_workers,
    shuffle,
    pin_memory=True,
    drop_last=False,
):
    """
    Construct a PyTorch DataLoader.
    """

    kwargs = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "drop_last": drop_last,
    }

    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2

    return DataLoader(
        **kwargs
    )


def build_dataloaders(
    data_root,
    image_size=336,
    batch_size=8,
    num_workers=4,
    pin_memory=True,
):
    """
    Build ESC-Net COCO-Stuff train and validation DataLoaders.

    Expected dataset structure:

        data_root/
        ├── images/
        │   ├── train2017/
        │   └── val2017/
        │
        └── annotations/
            ├── train2017/
            └── val2017/

    Returns
    -------
    train_loader
    val_loader
    """

    train_images = (
        f"{data_root}/images/train2017"
    )

    train_masks = (
        f"{data_root}/annotations/train2017"
    )

    val_images = (
        f"{data_root}/images/val2017"
    )

    val_masks = (
        f"{data_root}/annotations/val2017"
    )

    # ---------------------------------------------------------
    # Datasets
    # ---------------------------------------------------------

    train_dataset = build_coco_stuff_dataset(
        image_dir=train_images,
        mask_dir=train_masks,
        image_size=image_size,
    )

    val_dataset = build_coco_stuff_dataset(
        image_dir=val_images,
        mask_dir=val_masks,
        image_size=image_size,
    )

    # ---------------------------------------------------------
    # DataLoaders
    # ---------------------------------------------------------

    train_loader = build_dataloader(
        dataset=train_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=True,
        pin_memory=pin_memory,
        drop_last=True,
    )

    val_loader = build_dataloader(
        dataset=val_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        pin_memory=pin_memory,
        drop_last=False,
    )

    return train_loader, val_loader