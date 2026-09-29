"""
Test ESC-Net spatial CLIP vision features.

Checks:
    - real COCO-Stuff batch
    - 336x336 input
    - OpenAI CLIP ViT-B/16
    - dense patch-token extraction
    - spatial feature shape
    - expected 21x21 patch grid
    - projected CLIP dimension
    - finite values
    - feature normalization

Expected for ViT-B/16 @ 336x336:

    input:
        [B, 3, 336, 336]

    CLIP patch grid:
        336 / 16 = 21

    spatial feature:
        [B, 512, 21, 21]
"""

import argparse

import torch

from datasets import build_dataloaders
from models.clip_encoder import ESCNetCLIPEncoder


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
    print("ESC-Net CLIP Vision Encoder Test")
    print("=" * 70)

    # ---------------------------------------------------------
    # CUDA
    # ---------------------------------------------------------

    print()
    print("Torch:", torch.__version__)
    print("Torch CUDA:", torch.version.cuda)
    print("CUDA available:", torch.cuda.is_available())

    assert torch.cuda.is_available(), (
        "This test should run on a GPU PBS node."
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
    masks = batch["mask"]

    print()
    print("Input batch:")
    print(
        "  Images:",
        tuple(images.shape),
    )
    print(
        "  Masks:",
        tuple(masks.shape),
    )
    print(
        "  Images pinned:",
        images.is_pinned(),
    )

    assert images.shape[1:] == (
        3,
        args.image_size,
        args.image_size,
    )

    # Non-blocking copy benefits from pin_memory=True.
    images = images.to(
        device,
        non_blocking=True,
    )

    print(
        "  Images device:",
        images.device,
    )

    # ---------------------------------------------------------
    # CLIP
    # ---------------------------------------------------------

    print()
    print(
        "Loading CLIP:",
        args.model,
    )

    encoder = ESCNetCLIPEncoder(
        model_name=args.model,
        device=device,
        fine_tune_attention=False,
    )

    encoder.eval()

    visual = encoder.model.visual

    # ---------------------------------------------------------
    # Inspect model geometry
    # ---------------------------------------------------------

    patch_size = (
        visual.conv1.kernel_size[0]
    )

    original_positional_tokens = (
        visual.positional_embedding.shape[0]
    )

    original_patch_tokens = (
        original_positional_tokens - 1
    )

    print()
    print("CLIP visual configuration:")

    print(
        "  Patch size:",
        patch_size,
    )

    print(
        "  Transformer width:",
        visual.conv1.out_channels,
    )

    print(
        "  Original positional tokens:",
        original_positional_tokens,
    )

    if visual.proj is not None:
        print(
            "  Projection shape:",
            tuple(visual.proj.shape),
        )

    grid_h = (
        args.image_size // patch_size
    )

    grid_w = (
        args.image_size // patch_size
    )

    print(
        "  Target patch grid:",
        f"{grid_h} x {grid_w}",
    )

    print(
        "  Target patch tokens:",
        grid_h * grid_w,
    )

    # ---------------------------------------------------------
    # Dense tokens
    # ---------------------------------------------------------

    print()
    print("Extracting dense CLIP tokens...")

    with torch.no_grad():

        dense = encoder.encode_image_dense(
            images,
            normalize=True,
        )

    print(
        "Dense feature shape:",
        tuple(dense.shape),
    )

    # Dense includes CLS.
    expected_dense_tokens = (
        1 + grid_h * grid_w
    )

    assert dense.shape[0] == args.batch_size

    assert dense.shape[1] == expected_dense_tokens

    # ---------------------------------------------------------
    # Spatial F_v
    # ---------------------------------------------------------

    print()
    print("Extracting ESC-Net spatial F_v...")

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

    print(
        "F_v device:",
        F_v.device,
    )

    # ---------------------------------------------------------
    # Numerical checks
    # ---------------------------------------------------------

    finite = torch.isfinite(
        F_v
    ).all()

    print(
        "All values finite:",
        finite.item(),
    )

    assert finite

    # Feature vectors live along channel dimension.
    norms = F_v.norm(
        dim=1
    )

    print(
        "Feature norm min:",
        norms.min().item(),
    )

    print(
        "Feature norm max:",
        norms.max().item(),
    )

    print(
        "Feature norm mean:",
        norms.mean().item(),
    )

    assert torch.allclose(
        norms,
        torch.ones_like(norms),
        atol=1e-4,
        rtol=1e-4,
    )

    # ---------------------------------------------------------
    # Spatial checks
    # ---------------------------------------------------------

    assert F_v.shape[0] == args.batch_size

    assert F_v.shape[-2] == grid_h
    assert F_v.shape[-1] == grid_w

    # ---------------------------------------------------------
    # ViT-B/16 specific expected result
    # ---------------------------------------------------------

    if (
        args.model == "ViT-B/16"
        and args.image_size == 336
    ):

        expected_shape = (
            args.batch_size,
            512,
            21,
            21,
        )

        print()
        print(
            "Expected ViT-B/16 shape:",
            expected_shape,
        )

        assert tuple(
            F_v.shape
        ) == expected_shape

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
    print("CLIP VISION ENCODER TEST PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()