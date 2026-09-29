"""
End-to-end test for the ESC-Net CLIP pipeline.

Pipeline:
    COCO-Stuff image
        ->
    CLIP spatial visual features F_v
        ->
    CLIP text features F_l
        ->
    Equation (1) cosine correlation
        ->
    C_v&l

Expected for ViT-B/16 @ 336x336:

    images:
        [B, 3, 336, 336]

    F_v:
        [B, 512, 21, 21]

    F_l:
        [171, 512]

    C_v&l:
        [B, 171, 21, 21]
"""

import argparse

import torch

from datasets import build_dataloaders

from datasets.coco_stuff_labels import (
    TRAIN_CLASS_NAMES,
    NUM_CLASSES,
)

from models import (
    ESCNetCLIPEncoder,
    VisionLanguageCorrelation,
)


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
        choices=[
            "ViT-B/16",
            "ViT-L/14",
        ],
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
    print("ESC-Net Vision-Language Correlation Test")
    print("=" * 70)

    # ---------------------------------------------------------
    # CUDA
    # ---------------------------------------------------------

    print()
    print("Torch:", torch.__version__)
    print("Torch CUDA:", torch.version.cuda)
    print("CUDA available:", torch.cuda.is_available())

    assert torch.cuda.is_available(), (
        "Run this test on a GPU PBS node."
    )

    device = torch.device("cuda")

    print(
        "GPU:",
        torch.cuda.get_device_name(0),
    )

    # ---------------------------------------------------------
    # DataLoader
    # ---------------------------------------------------------

    print()
    print("Building COCO-Stuff DataLoader...")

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

    images = batch["image"]

    print()
    print(
        "Input images:",
        tuple(images.shape),
    )

    print(
        "Image IDs:",
        batch["image_id"],
    )

    images = images.to(
        device,
        non_blocking=True,
    )

    # ---------------------------------------------------------
    # CLIP
    # ---------------------------------------------------------

    print()
    print(
        "Loading OpenAI CLIP:",
        args.model,
    )

    encoder = ESCNetCLIPEncoder(
        model_name=args.model,
        device=device,
        fine_tune_attention=False,
    )

    encoder.eval()

    # ---------------------------------------------------------
    # Visual features
    # ---------------------------------------------------------

    print()
    print("Encoding visual features...")

    with torch.no_grad():

        F_v = encoder.encode_image_spatial(
            images,
            normalize=True,
        )

    print(
        "F_v shape:",
        tuple(F_v.shape),
    )

    print(
        "F_v dtype:",
        F_v.dtype,
    )

    # ---------------------------------------------------------
    # Text features
    # ---------------------------------------------------------

    print()
    print("Encoding text features...")

    with torch.no_grad():

        F_l = encoder.encode_text(
            TRAIN_CLASS_NAMES,
            normalize=True,
        )

    print(
        "F_l shape:",
        tuple(F_l.shape),
    )

    print(
        "F_l dtype:",
        F_l.dtype,
    )

    print(
        "Number of classes:",
        len(TRAIN_CLASS_NAMES),
    )

    assert len(
        TRAIN_CLASS_NAMES
    ) == NUM_CLASSES

    # ---------------------------------------------------------
    # Correlation
    # ---------------------------------------------------------

    print()
    print(
        "Computing Equation (1) correlation..."
    )

    correlation_module = (
        VisionLanguageCorrelation(
            normalize=True
        ).to(device)
    )

    with torch.no_grad():

        C_vl = correlation_module(
            F_v,
            F_l,
        )

    print()
    print(
        "C_v&l shape:",
        tuple(C_vl.shape),
    )

    print(
        "C_v&l dtype:",
        C_vl.dtype,
    )

    print(
        "C_v&l device:",
        C_vl.device,
    )

    # ---------------------------------------------------------
    # Numerical checks
    # ---------------------------------------------------------

    finite = torch.isfinite(
        C_vl
    ).all()

    print(
        "All correlation values finite:",
        finite.item(),
    )

    correlation_min = (
        C_vl.min().item()
    )

    correlation_max = (
        C_vl.max().item()
    )

    correlation_mean = (
        C_vl.mean().item()
    )

    print(
        "Correlation min:",
        correlation_min,
    )

    print(
        "Correlation max:",
        correlation_max,
    )

    print(
        "Correlation mean:",
        correlation_mean,
    )

    assert finite

    # Small tolerance for floating-point error.
    assert correlation_min >= -1.0001

    assert correlation_max <= 1.0001

    # ---------------------------------------------------------
    # Shape checks
    # ---------------------------------------------------------

    batch_size = images.shape[0]

    assert C_vl.shape[0] == batch_size

    assert C_vl.shape[1] == NUM_CLASSES

    assert (
        C_vl.shape[-2:]
        ==
        F_v.shape[-2:]
    )

    # ---------------------------------------------------------
    # ViT-B/16 @ 336-specific check
    # ---------------------------------------------------------

    if (
        args.model == "ViT-B/16"
        and args.image_size == 336
    ):

        expected_Fv = (
            batch_size,
            512,
            21,
            21,
        )

        expected_Fl = (
            171,
            512,
        )

        expected_C = (
            batch_size,
            171,
            21,
            21,
        )

        assert tuple(
            F_v.shape
        ) == expected_Fv

        assert tuple(
            F_l.shape
        ) == expected_Fl

        assert tuple(
            C_vl.shape
        ) == expected_C

        print()
        print(
            "Expected F_v:",
            expected_Fv,
        )

        print(
            "Expected F_l:",
            expected_Fl,
        )

        print(
            "Expected C_v&l:",
            expected_C,
        )

    # ---------------------------------------------------------
    # Check a few classes
    # ---------------------------------------------------------

    print()
    print("Example classes:")

    example_indices = [
        0,
        2,
        7,
        145,
    ]

    for class_idx in example_indices:

        class_name = (
            TRAIN_CLASS_NAMES[
                class_idx
            ]
        )

        class_map = C_vl[
            0,
            class_idx,
        ]

        print(
            f"  class {class_idx:3d} "
            f"({class_name:20s}) "
            f"min={class_map.min().item():.4f} "
            f"max={class_map.max().item():.4f} "
            f"mean={class_map.mean().item():.4f}"
        )

    # ---------------------------------------------------------
    # GPU memory
    # ---------------------------------------------------------

    print()
    print(
        "GPU memory allocated:",
        f"{torch.cuda.memory_allocated() / 1024**2:.2f} MB",
    )

    print(
        "GPU memory reserved:",
        f"{torch.cuda.memory_reserved() / 1024**2:.2f} MB",
    )

    print()
    print("=" * 70)
    print("VISION-LANGUAGE CORRELATION TEST PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()