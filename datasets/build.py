"""
COCO-Stuff datasets and loaders: images [B, 3, 336, 336], masks
[B, 336, 336] with labels 0..170 and 255 = ignore.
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
    resize_mask=False keeps masks at their original size for mIoU
    (batch size 1). augment: CAT-Seg training augmentation.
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
    dataset, batch_size, num_workers, shuffle, pin_memory=True, drop_last=False
):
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

    return DataLoader(**kwargs)
