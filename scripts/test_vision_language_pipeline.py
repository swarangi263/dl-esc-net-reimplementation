"""
Integration test for the complete ESC-Net CLIP pipeline.

Checks:
    - COCO-Stuff DataLoader
    - CLIP visual features F_v
    - CLIP text features F_l
    - Equation (1) correlation C_v&l
    - wrapper API

Expected for ViT-B/16 @ 336x336:

    images       : [B, 3, 336, 336]
    F_v          : [B, 512, 21, 21]
    F_l          : [171, 512]
    correlation  : [B, 171, 21, 21]
"""

import argparse

import torch

from datasets import build_dataloaders
from datasets.coco_stuff_labels import (
    TRAIN_CLASS_NAMES,
    NUM_CLASSES,
)

from models import ESCNetVisionLanguagePipeline


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-root",
        type=str,
        required=True,
    )

    parser.add_argument(
        "--model",
        type=str,
        default="ViT-B/16",
    )

    parser.add_argument(
        "--image-size",
        type=int,
        default=336,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=2,
    )

    return parser.parse_args()


def main():

    args = parse_args()

    print("=" * 70)
    print("ESC-Net Vision-Language Pipeline Integration Test")
    print("=" * 70)

    assert torch.cuda.is_available()

    device = torch.device("cuda")

    print()
    print("GPU:", torch.cuda.get_device_name(0))
    print("Model:", args.model)

    # ---------------------------------------------------------
    # Data
    # ---------------------------------------------------------

    train_loader, _ = build_dataloaders(
        data_root=args.data_root,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    batch = next(
        iter(train_loader)
    )

    images = batch["image"].to(
        device,
        non_blocking=True,
    )

    print()
    print(
        "Input:",
        tuple(images.shape),
    )

    # ---------------------------------------------------------
    # Full clip pipeline
    # ---------------------------------------------------------

    model = ESCNetVisionLanguagePipeline(
        model_name=args.model,
        device=device,
        fine_tune_attention=False,
    )

    model.eval()

    with torch.no_grad():

        outputs = model(
            images,
            TRAIN_CLASS_NAMES,
        )

    F_v = outputs[
        "vision_features"
    ]

    F_l = outputs[
        "text_features"
    ]

    C_vl = outputs[
        "correlation"
    ]

    # ---------------------------------------------------------
    # Print outputs
    # ---------------------------------------------------------

    print()
    print(
        "F_v:",
        tuple(F_v.shape),
    )

    print(
        "F_l:",
        tuple(F_l.shape),
    )

    print(
        "C_v&l:",
        tuple(C_vl.shape),
    )

    # ---------------------------------------------------------
    # General checks
    # ---------------------------------------------------------

    assert F_v.ndim == 4
    assert F_l.ndim == 2
    assert C_vl.ndim == 4

    assert F_l.shape[0] == NUM_CLASSES
    assert C_vl.shape[1] == NUM_CLASSES

    assert F_v.shape[1] == F_l.shape[1]

    assert C_vl.shape[-2:] == F_v.shape[-2:]

    assert torch.isfinite(F_v).all()
    assert torch.isfinite(F_l).all()
    assert torch.isfinite(C_vl).all()

    assert C_vl.min() >= -1.0001
    assert C_vl.max() <= 1.0001

    # ---------------------------------------------------------
    # ViT-B/16-specific checks
    # ---------------------------------------------------------

    if (
        args.model == "ViT-B/16"
        and args.image_size == 336
    ):

        assert tuple(F_v.shape) == (
            args.batch_size,
            512,
            21,
            21,
        )

        assert tuple(F_l.shape) == (
            171,
            512,
        )

        assert tuple(C_vl.shape) == (
            args.batch_size,
            171,
            21,
            21,
        )

    print()
    print(
        "Correlation range:",
        C_vl.min().item(),
        "to",
        C_vl.max().item(),
    )

    print()
    print("=" * 70)
    print("FULL CLIP PIPELINE: PASS")
    print("=" * 70)


if __name__ == "__main__":
    main()