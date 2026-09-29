"""
Inspect COCO-Stuff image/mask pairs for ESC-Net.

Checks:
    - dataset length
    - image and mask tensor shapes
    - dtypes
    - unique semantic label IDs
    - min/max label IDs
    - image normalization statistics
    - a small number of samples

Run example:
    python scripts/inspect_coco.py \
        --image-dir /path/to/train2017 \
        --mask-dir /path/to/train2017_masks
"""

import argparse

import torch
from torch.utils.data import DataLoader

from datasets import (
    COCOStuffDataset,
    build_transform,
)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image-dir",
        type=str,
        required=True,
        help="Directory containing COCO RGB .jpg images.",
    )

    parser.add_argument(
        "--mask-dir",
        type=str,
        required=True,
        help="Directory containing COCO-Stuff semantic .png masks.",
    )

    parser.add_argument(
        "--image-size",
        type=int,
        default=336,
        help="ESC-Net input resolution.",
    )

    parser.add_argument(
        "--num-samples",
        type=int,
        default=5,
        help="Number of individual samples to inspect.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Small batch size for DataLoader sanity check.",
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help=(
            "Use 0 initially for debugging. "
            "Increase later after the loader is verified."
        ),
    )

    return parser.parse_args()


def inspect_single_samples(
    dataset,
    num_samples,
    image_size,
):
    print()
    print("=" * 70)
    print("INDIVIDUAL SAMPLE INSPECTION")
    print("=" * 70)

    num_samples = min(
        num_samples,
        len(dataset),
    )

    global_labels = set()

    for index in range(num_samples):

        sample = dataset[index]

        image = sample["image"]
        mask = sample["mask"]

        unique_labels = torch.unique(mask)

        global_labels.update(
            unique_labels.cpu().tolist()
        )

        print()
        print(f"Sample {index}")
        print("-" * 70)

        print(
            "Image ID:",
            sample["image_id"],
        )

        print(
            "Image path:",
            sample["image_path"],
        )

        print(
            "Mask path:",
            sample["mask_path"],
        )

        print(
            "Image shape:",
            tuple(image.shape),
        )

        print(
            "Image dtype:",
            image.dtype,
        )

        print(
            "Mask shape:",
            tuple(mask.shape),
        )

        print(
            "Mask dtype:",
            mask.dtype,
        )

        print(
            "Mask min:",
            mask.min().item(),
        )

        print(
            "Mask max:",
            mask.max().item(),
        )

        print(
            "Unique mask IDs:",
            unique_labels.cpu().tolist(),
        )

        print(
            "Number of unique IDs:",
            unique_labels.numel(),
        )

        print(
            "Image finite:",
            torch.isfinite(image).all().item(),
        )

        print(
            "Mask finite:",
            torch.isfinite(
                mask.float()
            ).all().item(),
        )

        # Expected transformed shapes.
        assert image.ndim == 3

        assert mask.ndim == 2

        assert image.shape[0] == 3

        assert image.shape[-2:] == (
            image_size,
            image_size,
        ), (
            "Unexpected image size: "
            f"{tuple(image.shape)}"
        )

        assert mask.shape == (
            336,
            336,
        ), (
            "Unexpected mask size: "
            f"{tuple(mask.shape)}"
        )

        assert image.dtype == torch.float32

        assert mask.dtype == torch.int64

    print()
    print("=" * 70)
    print("LABELS OBSERVED ACROSS INSPECTED SAMPLES")
    print("=" * 70)

    global_labels = sorted(
        global_labels
    )

    print(
        "Observed labels:",
        global_labels,
    )

    print(
        "Observed label count:",
        len(global_labels),
    )


def inspect_dataloader(
    dataset,
    batch_size,
    num_workers,
    image_size,
):
    print()
    print("=" * 70)
    print("DATALOADER TEST")
    print("=" * 70)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )

    batch = next(
        iter(loader)
    )

    images = batch["image"]
    masks = batch["mask"]

    print()
    print(
        "Batch image shape:",
        tuple(images.shape),
    )

    print(
        "Batch mask shape:",
        tuple(masks.shape),
    )

    print(
        "Batch image dtype:",
        images.dtype,
    )

    print(
        "Batch mask dtype:",
        masks.dtype,
    )

    print(
        "Batch image finite:",
        torch.isfinite(images).all().item(),
    )

    print(
        "Batch mask labels:",
        torch.unique(masks).cpu().tolist(),
    )

    assert images.ndim == 4

    assert masks.ndim == 3

    assert images.shape[1:] == (
        3,
        image_size,
        image_size,
    )

    assert masks.shape[1:] == (
        image_size,
        image_size,
    )

    print()
    print("DataLoader batch test PASSED.")


def main():

    args = parse_args()

    print("=" * 70)
    print("ESC-Net COCO-Stuff Dataset Inspection")
    print("=" * 70)

    print()
    print(
        "Image directory:",
        args.image_dir,
    )

    print(
        "Mask directory:",
        args.mask_dir,
    )

    print(
        "Target image size:",
        args.image_size,
    )

    # ---------------------------------------------------------
    # Build paper-consistent transform
    # ---------------------------------------------------------

    transform = build_transform(
        image_size=args.image_size,
        normalize=True,
    )

    # ---------------------------------------------------------
    # Build dataset
    # ---------------------------------------------------------

    dataset = COCOStuffDataset(
        image_dir=args.image_dir,
        mask_dir=args.mask_dir,
        transform=transform,
        verify_files=True,
    )

    print()
    print(
        "Number of valid samples:",
        len(dataset),
    )

    # ---------------------------------------------------------
    # Individual samples
    # ---------------------------------------------------------

    inspect_single_samples(
        dataset=dataset,
        num_samples=args.num_samples,
        image_size=args.image_size,
    )

    # ---------------------------------------------------------
    # Small DataLoader test
    # ---------------------------------------------------------

    inspect_dataloader(
        dataset=dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=args.image_size,
    )

    print()
    print("=" * 70)
    print("DATASET INSPECTION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()