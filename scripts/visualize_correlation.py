"""
Visualize ESC-Net's initial CLIP vision-language correlation maps.

Pipeline:
    image
      ->
    CLIP F_v
      +
    CLIP F_l
      ->
    C_v&l

For a selected COCO-Stuff sample, the script:

    1. loads the image + GT mask
    2. identifies semantic classes present in GT
    3. computes all 171 CLIP correlation maps
    4. selects a few classes actually present
    5. upsamples their 21x21 correlation maps
    6. overlays them on the input image
    7. saves a visualization PNG
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from datasets.build import build_coco_stuff_dataset
from datasets.coco_stuff_labels import (
    TRAIN_CLASS_NAMES,
    IGNORE_INDEX,
)

from models import (
    ESCNetCLIPEncoder,
    VisionLanguageCorrelation,
)

from datasets.transforms import (
    CLIP_MEAN,
    CLIP_STD,
)


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-root",
        type=str,
        required=True,
    )

    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["train", "val"],
    )

    parser.add_argument(
        "--sample-index",
        type=int,
        default=0,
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
        "--max-classes",
        type=int,
        default=6,
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/correlation_vis",
    )

    return parser.parse_args()


def denormalize_clip_image(
    image: torch.Tensor,
):
    """
    Convert CLIP-normalized image [3,H,W]
    back to displayable RGB [H,W,3].
    """

    mean = torch.tensor(
        CLIP_MEAN,
        dtype=image.dtype,
        device=image.device,
    ).view(3, 1, 1)

    std = torch.tensor(
        CLIP_STD,
        dtype=image.dtype,
        device=image.device,
    ).view(3, 1, 1)

    image = (
        image * std
        + mean
    )

    image = image.clamp(
        0,
        1,
    )

    image = image.permute(
        1,
        2,
        0,
    )

    return image.cpu().numpy()


def select_present_classes(
    mask,
    max_classes,
):
    """
    Select semantic classes actually present in GT.

    Classes are ranked by pixel area so the visualization
    prioritizes visible regions rather than tiny objects.
    """

    class_ids, counts = torch.unique(
        mask,
        return_counts=True,
    )

    valid = (
        class_ids != IGNORE_INDEX
    )

    class_ids = class_ids[valid]
    counts = counts[valid]

    if class_ids.numel() == 0:
        raise RuntimeError(
            "Selected sample contains no valid semantic labels."
        )

    order = torch.argsort(
        counts,
        descending=True,
    )

    class_ids = class_ids[
        order
    ]

    return class_ids[
        :max_classes
    ].tolist()


def main():

    args = parse_args()

    print("=" * 70)
    print("ESC-Net Correlation Visualization")
    print("=" * 70)

    assert torch.cuda.is_available()

    device = torch.device(
        "cuda"
    )

    print()
    print(
        "GPU:",
        torch.cuda.get_device_name(0),
    )

    # ---------------------------------------------------------
    # Dataset paths
    # ---------------------------------------------------------

    split_dir = (
        "train2017"
        if args.split == "train"
        else "val2017"
    )

    image_dir = (
        f"{args.data_root}/"
        f"images/{split_dir}"
    )

    mask_dir = (
        f"{args.data_root}/"
        f"annotations/{split_dir}"
    )

    dataset = build_coco_stuff_dataset(
        image_dir=image_dir,
        mask_dir=mask_dir,
        image_size=args.image_size,
    )

    if (
        args.sample_index < 0
        or args.sample_index >= len(dataset)
    ):
        raise ValueError(
            f"sample-index {args.sample_index} "
            f"outside dataset range."
        )

    sample = dataset[
        args.sample_index
    ]

    image = sample["image"]
    mask = sample["mask"]

    image_id = sample[
        "image_id"
    ]

    print()
    print(
        "Image ID:",
        image_id,
    )

    print(
        "Image:",
        tuple(image.shape),
    )

    print(
        "Mask:",
        tuple(mask.shape),
    )

    # ---------------------------------------------------------
    # Find classes present in GT
    # ---------------------------------------------------------

    selected_ids = (
        select_present_classes(
            mask,
            max_classes=args.max_classes,
        )
    )

    print()
    print(
        "Selected GT classes:"
    )

    for class_id in selected_ids:

        print(
            f"  {class_id:3d}: "
            f"{TRAIN_CLASS_NAMES[class_id]}"
        )

    # ---------------------------------------------------------
    # CLIP
    # ---------------------------------------------------------

    encoder = ESCNetCLIPEncoder(
        model_name=args.model,
        device=device,
        fine_tune_attention=False,
    )

    encoder.eval()

    correlation_module = (
        VisionLanguageCorrelation(
            normalize=True
        ).to(device)
    )

    image_gpu = (
        image
        .unsqueeze(0)
        .to(
            device,
            non_blocking=True,
        )
    )

    # ---------------------------------------------------------
    # F_v + F_l + Equation (1)
    # ---------------------------------------------------------

    with torch.no_grad():

        F_v = (
            encoder.encode_image_spatial(
                image_gpu,
                normalize=True,
            )
        )

        F_l = encoder.encode_text(
            TRAIN_CLASS_NAMES,
            normalize=True,
        )

        C_vl = correlation_module(
            F_v,
            F_l,
        )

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
    # Upsample correlation to input resolution
    # ---------------------------------------------------------

    correlation_up = F.interpolate(
        C_vl,
        size=(
            args.image_size,
            args.image_size,
        ),
        mode="bilinear",
        align_corners=False,
    )

    # ---------------------------------------------------------
    # Prepare image
    # ---------------------------------------------------------

    display_image = (
        denormalize_clip_image(
            image
        )
    )

    # ---------------------------------------------------------
    # Plot
    # ---------------------------------------------------------

    num_plots = (
        2
        + len(selected_ids)
    )

    fig, axes = plt.subplots(
        1,
        num_plots,
        figsize=(
            4 * num_plots,
            4,
        ),
    )

    # Original
    axes[0].imshow(
        display_image
    )

    axes[0].set_title(
        "Input"
    )

    axes[0].axis(
        "off"
    )

    # GT mask
    gt_display = mask.cpu().numpy()

    gt_display = np.ma.masked_where(
        gt_display == IGNORE_INDEX,
        gt_display,
    )

    axes[1].imshow(
        gt_display,
        interpolation="nearest",
    )

    axes[1].set_title(
        "Ground Truth"
    )

    axes[1].axis(
        "off"
    )

    # ---------------------------------------------------------
    # Correlation heatmaps
    # ---------------------------------------------------------

    for plot_idx, class_id in enumerate(
        selected_ids,
        start=2,
    ):

        corr = (
            correlation_up[
                0,
                class_id,
            ]
            .detach()
            .cpu()
            .numpy()
        )

        axes[
            plot_idx
        ].imshow(
            display_image
        )

        axes[
            plot_idx
        ].imshow(
            corr,
            alpha=0.55,
        )

        class_name = (
            TRAIN_CLASS_NAMES[
                class_id
            ]
        )

        axes[
            plot_idx
        ].set_title(
            f"{class_name}\n"
            f"max={corr.max():.3f}"
        )

        axes[
            plot_idx
        ].axis(
            "off"
        )

    plt.tight_layout()

    # ---------------------------------------------------------
    # Save
    # ---------------------------------------------------------

    output_dir = Path(
        args.output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        output_dir
        /
        f"{image_id}_correlation.png"
    )

    plt.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(
        fig
    )

    print()
    print(
        "Saved:",
        output_path,
    )

    print()
    print("=" * 70)
    print("CORRELATION VISUALIZATION PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()