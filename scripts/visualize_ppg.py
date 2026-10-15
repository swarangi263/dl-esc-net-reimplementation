"""
Visualize the ESC-Net Pseudo Prompt Generator, panel by panel, in the
style of Figure 3 of the paper.

For one COCO-Stuff sample and the largest GT classes it saves a grid:

    columns:
        input + pseudo points
        (a) correlation C^n_v&l
        (b) probability (softmax / temperature)
        (c) foreground  (prob > alpha)
        (d) k-means regions
        (e) region probability + pseudo points
        GT mask of class n

    rows:
        one per selected class

Points are drawn as stars, one color per region. Every map is drawn
in input-image pixel coordinates so points and cells line up.

Use this to tune alpha / temperature: (c) should cover the object
roughly, and the stars should sit on the object in the GT column.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from matplotlib.colors import to_rgb

from datasets.build import build_coco_stuff_dataset
from datasets.coco_stuff_labels import TRAIN_CLASS_NAMES

from models import (
    ESCNetCLIPEncoder,
    VisionLanguageCorrelation,
    PseudoPromptGenerator,
)

from scripts.visualize_correlation import (
    denormalize_clip_image,
    select_present_classes,
)


REGION_COLORS = [
    "tab:red",
    "tab:blue",
    "tab:green",
    "tab:orange",
    "tab:purple",
    "tab:cyan",
    "tab:pink",
    "tab:olive",
]


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["train", "val"],
    )
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--model", type=str, default="ViT-B/16")
    parser.add_argument("--image-size", type=int, default=336)
    parser.add_argument("--max-classes", type=int, default=4)
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/ppg_vis",
    )

    # PPG hyperparameters (defaults == configs/escnet.yaml)
    parser.add_argument("--num-objects", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=0.01)
    parser.add_argument(
        "--softmax-dim",
        type=str,
        default="class",
        choices=["class", "spatial"],
    )
    parser.add_argument("--kmeans-iters", type=int, default=10)

    return parser.parse_args()


def show_map(ax, values, image_size, title, **kwargs):
    """
    Draw an H x W feature map stretched over the input image frame.
    """

    ax.imshow(
        values,
        extent=(-0.5, image_size - 0.5, image_size - 0.5, -0.5),
        interpolation="nearest",
        **kwargs,
    )

    ax.set_title(title, fontsize=9)
    ax.axis("off")


def draw_points(ax, points, valid):

    for k in range(points.shape[0]):

        if not valid[k]:
            continue

        ax.scatter(
            points[k, 0],
            points[k, 1],
            marker="*",
            s=140,
            c=REGION_COLORS[k % len(REGION_COLORS)],
            edgecolors="white",
            linewidths=0.8,
        )


def main():

    args = parse_args()

    print("=" * 70)
    print("ESC-Net PPG Visualization")
    print("=" * 70)

    assert torch.cuda.is_available()

    device = torch.device("cuda")

    # ---------------------------------------------------------
    # Sample
    # ---------------------------------------------------------

    split_dir = "train2017" if args.split == "train" else "val2017"

    dataset = build_coco_stuff_dataset(
        image_dir=f"{args.data_root}/images/{split_dir}",
        mask_dir=f"{args.data_root}/annotations/{split_dir}",
        image_size=args.image_size,
    )

    sample = dataset[args.sample_index]

    image = sample["image"]
    mask = sample["mask"]
    image_id = sample["image_id"]

    selected_ids = select_present_classes(
        mask,
        max_classes=args.max_classes,
    )

    print()
    print("Image ID:", image_id)
    print("Selected GT classes:")

    for class_id in selected_ids:
        print(f"  {class_id:3d}: {TRAIN_CLASS_NAMES[class_id]}")

    # ---------------------------------------------------------
    # CLIP -> correlation -> PPG (all 171 classes, so the class
    # softmax sees the full vocabulary)
    # ---------------------------------------------------------

    encoder = ESCNetCLIPEncoder(
        model_name=args.model,
        device=device,
        fine_tune_attention=False,
    )

    encoder.eval()

    correlation_module = VisionLanguageCorrelation(normalize=True)

    ppg = PseudoPromptGenerator(
        num_objects=args.num_objects,
        alpha=args.alpha,
        temperature=args.temperature,
        softmax_dim=args.softmax_dim,
        kmeans_iters=args.kmeans_iters,
        image_size=args.image_size,
    )

    with torch.no_grad():

        F_v = encoder.encode_image_spatial(
            image.unsqueeze(0).to(device),
            normalize=True,
        )

        F_l = encoder.encode_text(
            TRAIN_CLASS_NAMES,
            normalize=True,
        )

        C_vl = correlation_module(F_v, F_l)

        out = ppg(C_vl)

    # ---------------------------------------------------------
    # Plot
    # ---------------------------------------------------------

    display_image = denormalize_clip_image(image)
    gt = mask.cpu().numpy()
    S = args.image_size

    num_cols = 7
    num_rows = len(selected_ids)

    fig, axes = plt.subplots(
        num_rows,
        num_cols,
        figsize=(2.6 * num_cols, 2.6 * num_rows),
        squeeze=False,
    )

    for row, class_id in enumerate(selected_ids):

        name = TRAIN_CLASS_NAMES[class_id]

        corr = C_vl[0, class_id].cpu().numpy()
        prob = out["probability"][0, class_id].cpu().numpy()
        fg = out["foreground"][0, class_id].cpu().numpy()
        clusters = out["cluster_ids"][0, class_id].cpu().numpy()
        region_prob = out["masks"][0, class_id].sum(0).cpu().numpy()
        points = out["points"][0, class_id].cpu().numpy()
        valid = out["valid"][0, class_id].cpu().numpy()

        ax = axes[row]

        # Input + points
        ax[0].imshow(display_image)
        draw_points(ax[0], points, valid)
        ax[0].set_title(f"{name}\n{int(valid.sum())} points", fontsize=9)
        ax[0].axis("off")

        # (a)
        show_map(
            ax[1], corr, S,
            f"(a) corr\n[{corr.min():.2f}, {corr.max():.2f}]",
            cmap="viridis",
        )

        # (b)
        show_map(
            ax[2], prob, S,
            f"(b) prob\nmax={prob.max():.2f}",
            cmap="magma",
            vmin=0.0,
            vmax=1.0 if args.softmax_dim == "class" else None,
        )

        # (c)
        show_map(
            ax[3], fg.astype(float), S,
            f"(c) prob > {args.alpha}\n{int(fg.sum())} cells",
            cmap="gray",
            vmin=0.0,
            vmax=1.0,
        )

        # (d)
        cluster_rgb = np.ones(clusters.shape + (3,))

        for k in range(args.num_objects):
            cluster_rgb[clusters == k] = to_rgb(
                REGION_COLORS[k % len(REGION_COLORS)]
            )

        show_map(ax[4], cluster_rgb, S, "(d) k-means regions")

        # (e)
        show_map(
            ax[5], region_prob, S,
            "(e) region prob + points",
            cmap="magma",
            vmin=0.0,
        )
        draw_points(ax[5], points, valid)

        # GT
        ax[6].imshow(display_image)
        ax[6].imshow(
            np.ma.masked_where(gt != class_id, np.ones_like(gt)),
            cmap="autumn",
            alpha=0.55,
            interpolation="nearest",
        )
        draw_points(ax[6], points, valid)
        ax[6].set_title("GT + points", fontsize=9)
        ax[6].axis("off")

    plt.tight_layout()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{image_id}_ppg.png"

    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print()
    print("Saved:", output_path)

    print()
    print("=" * 70)
    print("PPG VISUALIZATION PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()
