"""
Test ESC-Net COCO-Stuff DataLoader.

Checks:
    - train/val dataset creation
    - batch shapes
    - label remapping
    - ignore index
    - multiple worker loading
    - pinned memory
    - basic DataLoader throughput

Expected:
    images: [B, 3, 336, 336]
    masks:  [B, 336, 336]

Valid segmentation IDs:
    0 ... 170

Ignore:
    255
"""

import argparse
import time

import torch
from torch.utils.data import DataLoader

from datasets.coco_stuff import COCOStuffDataset
from datasets.transforms import build_transform
from datasets.coco_stuff_labels import (
    NUM_CLASSES,
    IGNORE_INDEX,
)


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-root",
        type=str,
        required=True,
    )

    parser.add_argument(
        "--image-size",
        type=int,
        default=336,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--num-batches",
        type=int,
        default=20,
        help="Number of batches used for throughput test.",
    )

    return parser.parse_args()


def build_dataset(
    image_dir,
    mask_dir,
    image_size,
):

    transform = build_transform(
        image_size=image_size,
        normalize=True,
    )

    dataset = COCOStuffDataset(
        image_dir=image_dir,
        mask_dir=mask_dir,
        transform=transform,
        verify_files=True,
        remap_labels=True,
    )

    return dataset


def build_loader(
    dataset,
    batch_size,
    num_workers,
    shuffle,
):

    kwargs = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": True,
        "drop_last": False,
    }

    # These options only make sense when workers exist.
    if num_workers > 0:

        kwargs["persistent_workers"] = True

        kwargs["prefetch_factor"] = 2

    loader = DataLoader(
        **kwargs
    )

    return loader


def inspect_batch(
    batch,
    split_name,
    image_size,
):

    images = batch["image"]
    masks = batch["mask"]

    print()
    print("=" * 70)
    print(f"{split_name.upper()} BATCH")
    print("=" * 70)

    print(
        "Image shape:",
        tuple(images.shape),
    )

    print(
        "Mask shape:",
        tuple(masks.shape),
    )

    print(
        "Image dtype:",
        images.dtype,
    )

    print(
        "Mask dtype:",
        masks.dtype,
    )

    print(
        "Image pinned:",
        images.is_pinned(),
    )

    print(
        "Image IDs:",
        batch["image_id"][:5],
    )

    labels = torch.unique(masks)

    print(
        "Unique labels in batch:",
        labels.tolist(),
    )

    valid_labels = labels[
        labels != IGNORE_INDEX
    ]

    print(
        "Valid min:",
        valid_labels.min().item(),
    )

    print(
        "Valid max:",
        valid_labels.max().item(),
    )

    print(
        "Void present:",
        bool(
            (labels == IGNORE_INDEX)
            .any()
        ),
    )

    # ---------------------------------------------------------
    # Shape tests
    # ---------------------------------------------------------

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

    # ---------------------------------------------------------
    # Type tests
    # ---------------------------------------------------------

    assert images.dtype == torch.float32

    assert masks.dtype == torch.int64

    # ---------------------------------------------------------
    # Numerical validity
    # ---------------------------------------------------------

    assert torch.isfinite(
        images
    ).all()

    assert valid_labels.min() >= 0

    assert valid_labels.max() < NUM_CLASSES

    print()
    print(
        f"{split_name} batch: PASS"
    )


def benchmark_loader(
    loader,
    num_batches,
    split_name,
):

    print()
    print("=" * 70)
    print(
        f"{split_name.upper()} DATALOADER THROUGHPUT"
    )
    print("=" * 70)

    start = time.perf_counter()

    total_images = 0
    batches_processed = 0

    for batch_idx, batch in enumerate(loader):

        total_images += batch[
            "image"
        ].shape[0]

        batches_processed += 1

        if batches_processed >= num_batches:
            break

    elapsed = (
        time.perf_counter()
        - start
    )

    images_per_second = (
        total_images / elapsed
    )

    batch_time = (
        elapsed /
        batches_processed
    )

    print(
        "Batches:",
        batches_processed,
    )

    print(
        "Images:",
        total_images,
    )

    print(
        f"Total time: {elapsed:.3f} s"
    )

    print(
        f"Average batch time: "
        f"{batch_time:.4f} s"
    )

    print(
        f"Throughput: "
        f"{images_per_second:.2f} images/s"
    )


def main():

    args = parse_args()

    train_image_dir = (
        f"{args.data_root}/"
        f"images/train2017"
    )

    train_mask_dir = (
        f"{args.data_root}/"
        f"annotations/train2017"
    )

    val_image_dir = (
        f"{args.data_root}/"
        f"images/val2017"
    )

    val_mask_dir = (
        f"{args.data_root}/"
        f"annotations/val2017"
    )

    print("=" * 70)
    print("ESC-Net DataLoader Test")
    print("=" * 70)

    print(
        "Data root:",
        args.data_root,
    )

    print(
        "Image size:",
        args.image_size,
    )

    print(
        "Batch size:",
        args.batch_size,
    )

    print(
        "Workers:",
        args.num_workers,
    )

    print(
        "Classes:",
        NUM_CLASSES,
    )

    print(
        "Ignore index:",
        IGNORE_INDEX,
    )

    # ---------------------------------------------------------
    # Datasets
    # ---------------------------------------------------------

    print()
    print("Building train dataset...")

    train_dataset = build_dataset(
        image_dir=train_image_dir,
        mask_dir=train_mask_dir,
        image_size=args.image_size,
    )

    print()
    print("Building val dataset...")

    val_dataset = build_dataset(
        image_dir=val_image_dir,
        mask_dir=val_mask_dir,
        image_size=args.image_size,
    )

    print()
    print(
        "Train samples:",
        len(train_dataset),
    )

    print(
        "Val samples:",
        len(val_dataset),
    )

    # ---------------------------------------------------------
    # DataLoaders
    # ---------------------------------------------------------

    train_loader = build_loader(
        dataset=train_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=True,
    )

    val_loader = build_loader(
        dataset=val_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
    )

    # ---------------------------------------------------------
    # First batch sanity tests
    # ---------------------------------------------------------

    train_batch = next(
        iter(train_loader)
    )

    inspect_batch(
        train_batch,
        split_name="train",
        image_size=args.image_size,
    )

    val_batch = next(
        iter(val_loader)
    )

    inspect_batch(
        val_batch,
        split_name="validation",
        image_size=args.image_size,
    )

    # ---------------------------------------------------------
    # Basic throughput benchmark
    # ---------------------------------------------------------

    benchmark_loader(
        train_loader,
        num_batches=args.num_batches,
        split_name="train",
    )

    benchmark_loader(
        val_loader,
        num_batches=min(
            args.num_batches,
            len(val_loader),
        ),
        split_name="validation",
    )

    print()
    print("=" * 70)
    print("ALL DATALOADER TESTS PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()