"""
Integration test: COCO-Stuff -> CLIP -> correlation -> PPG -> SAM
prompt encoder.

Everything up to and including SAM's prompt encoder is run on real
validation images. Nothing after it (SAM transformer block, VLF,
decoder) exists yet.

Checks (hard assertions):
    - shapes of every intermediate tensor
    - finite values
    - SAM prompt-encoder weights load with strict=True

Diagnostics (printed, not asserted, because CLIP is not fine-tuned
yet):

    class recall     fraction of GT classes (>= min-area of the image)
                     that received at least one valid pseudo point

    class precision  fraction of prompted classes that are present
                     in the GT at all

    point hit rate   fraction of valid pseudo points that land on a
                     GT pixel of their own class

    random baseline  expected hit rate if each prompted class put its
                     points at uniformly random pixels (= the area of
                     that class in the image, averaged the same way)

A working PPG has hit rate clearly above the random baseline.

Expected shapes for ViT-B/16 @ 336, batch B:

    images        [B, 3, 336, 336]
    F_v           [B, 512, 21, 21]
    C_v&l         [B, 171, 21, 21]
    points        [B, 171, 5, 2]
    masks         [B, 171, 5, 21, 21]
    P_sparse      [B, 171, 6, 256]
    P_dense       [B, 171, 256, 21, 21]
"""

import argparse
import time

import torch

from datasets.build import (
    build_coco_stuff_dataset,
    build_dataloader,
)
from datasets.coco_stuff_labels import (
    TRAIN_CLASS_NAMES,
    NUM_CLASSES,
    IGNORE_INDEX,
)

from models import (
    ESCNetVisionLanguagePipeline,
    PseudoPromptGenerator,
    SAMPromptEncoderBridge,
)


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--sam-checkpoint", type=str, required=True)
    parser.add_argument("--model", type=str, default="ViT-B/16")
    parser.add_argument("--image-size", type=int, default=336)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-batches", type=int, default=10)
    parser.add_argument("--num-workers", type=int, default=2)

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

    parser.add_argument(
        "--min-area",
        type=float,
        default=0.01,
        help="GT classes smaller than this image fraction are "
             "ignored for class recall.",
    )

    return parser.parse_args()


def prompt_statistics(
    ppg_out,
    masks_gt,
    min_area,
):
    """
    Accumulate the diagnostics described in the module docstring for
    one batch. Returns a dict of raw counts.
    """

    batch_size = masks_gt.shape[0]
    image_h, image_w = masks_gt.shape[-2:]

    valid = ppg_out["valid"]
    points = ppg_out["points"]

    has_prompt = valid.any(dim=-1)

    stats = {
        "gt_classes": 0,
        "gt_classes_prompted": 0,
        "prompted_classes": 0,
        "prompted_classes_present": 0,
        "valid_points": 0,
        "point_hits": 0,
        "random_hits": 0.0,
    }

    for b in range(batch_size):

        gt = masks_gt[b]

        labelled = gt != IGNORE_INDEX
        num_labelled = labelled.sum().clamp(min=1)

        area = torch.bincount(
            gt[labelled].flatten(),
            minlength=NUM_CLASSES,
        )[:NUM_CLASSES].float() / num_labelled

        present = area > 0
        large = area >= min_area

        stats["gt_classes"] += large.sum().item()
        stats["gt_classes_prompted"] += (
            large & has_prompt[b]
        ).sum().item()

        stats["prompted_classes"] += has_prompt[b].sum().item()
        stats["prompted_classes_present"] += (
            present & has_prompt[b]
        ).sum().item()

        n_idx, k_idx = torch.nonzero(valid[b], as_tuple=True)

        if n_idx.numel() == 0:
            continue

        xy = points[b, n_idx, k_idx].round().long()

        x = xy[:, 0].clamp(0, image_w - 1)
        y = xy[:, 1].clamp(0, image_h - 1)

        stats["valid_points"] += n_idx.numel()
        stats["point_hits"] += (gt[y, x] == n_idx).sum().item()
        stats["random_hits"] += area[n_idx].sum().item()

    return stats


def main():

    args = parse_args()

    print("=" * 70)
    print("ESC-Net Pipeline Test: CLIP -> PPG -> SAM Prompt Encoder")
    print("=" * 70)

    assert torch.cuda.is_available()

    device = torch.device("cuda")

    print()
    print("GPU:", torch.cuda.get_device_name(0))
    print("Model:", args.model)
    print("SAM checkpoint:", args.sam_checkpoint)

    print()
    print("PPG:")
    print("  num_objects :", args.num_objects)
    print("  softmax_dim :", args.softmax_dim)
    print("  temperature :", args.temperature)
    print("  alpha       :", args.alpha)
    print("  kmeans_iters:", args.kmeans_iters)

    # ---------------------------------------------------------
    # Data (validation split, fixed order)
    # ---------------------------------------------------------

    dataset = build_coco_stuff_dataset(
        image_dir=f"{args.data_root}/images/val2017",
        mask_dir=f"{args.data_root}/annotations/val2017",
        image_size=args.image_size,
    )

    loader = build_dataloader(
        dataset=dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
    )

    # ---------------------------------------------------------
    # Modules
    # ---------------------------------------------------------

    clip_pipeline = ESCNetVisionLanguagePipeline(
        model_name=args.model,
        device=device,
        fine_tune_attention=False,
    )

    clip_pipeline.eval()

    ppg = PseudoPromptGenerator(
        num_objects=args.num_objects,
        alpha=args.alpha,
        temperature=args.temperature,
        softmax_dim=args.softmax_dim,
        kmeans_iters=args.kmeans_iters,
        image_size=args.image_size,
    )

    patch_size = (
        clip_pipeline.clip_encoder.model.visual.conv1.kernel_size[0]
    )

    grid = args.image_size // patch_size

    bridge = SAMPromptEncoderBridge(
        feature_size=grid,
        image_size=args.image_size,
        checkpoint=args.sam_checkpoint,
    ).to(device)

    bridge.eval()

    num_expected = len(bridge.prompt_encoder.state_dict())

    print()
    print(
        f"SAM prompt encoder: loaded "
        f"{bridge.num_loaded_tensors}/{num_expected} tensors"
    )

    assert bridge.num_loaded_tensors == num_expected

    # ---------------------------------------------------------
    # Run
    # ---------------------------------------------------------

    totals = None
    ppg_time = 0.0
    bridge_time = 0.0

    torch.cuda.reset_peak_memory_stats()

    for batch_idx, batch in enumerate(loader):

        if batch_idx >= args.num_batches:
            break

        images = batch["image"].to(device, non_blocking=True)
        masks_gt = batch["mask"].to(device, non_blocking=True)

        with torch.no_grad():

            clip_out = clip_pipeline(
                images,
                TRAIN_CLASS_NAMES,
            )

            C_vl = clip_out["correlation"]

            torch.cuda.synchronize()
            start = time.perf_counter()

            ppg_out = ppg(C_vl)

            torch.cuda.synchronize()
            ppg_time += time.perf_counter() - start
            start = time.perf_counter()

            prompts = bridge(
                ppg_out["points"],
                ppg_out["point_labels"],
                ppg_out["masks"],
            )

            torch.cuda.synchronize()
            bridge_time += time.perf_counter() - start

        # -----------------------------------------------------
        # Shape checks (first batch printed)
        # -----------------------------------------------------

        B = images.shape[0]
        N = NUM_CLASSES
        K = args.num_objects
        C = clip_out["vision_features"].shape[1]

        expected = {
            "F_v": (clip_out["vision_features"], (B, C, grid, grid)),
            "C_v&l": (C_vl, (B, N, grid, grid)),
            "points": (ppg_out["points"], (B, N, K, 2)),
            "point_labels": (ppg_out["point_labels"], (B, N, K)),
            "masks": (ppg_out["masks"], (B, N, K, grid, grid)),
            "P_sparse": (prompts["sparse"], (B, N, K + 1, 256)),
            "P_dense": (prompts["dense"], (B, N, 256, grid, grid)),
            "dense_pe": (prompts["dense_pe"], (1, 256, grid, grid)),
        }

        if batch_idx == 0:
            print()

        for name, (tensor, shape) in expected.items():

            if batch_idx == 0:
                print(f"{name:13s}: {tuple(tensor.shape)}")

            assert tuple(tensor.shape) == shape, (
                f"{name}: expected {shape}, got {tuple(tensor.shape)}"
            )

            if tensor.is_floating_point():
                assert torch.isfinite(tensor).all(), (
                    f"{name} has non-finite values"
                )

        stats = prompt_statistics(
            ppg_out,
            masks_gt,
            args.min_area,
        )

        if totals is None:
            totals = stats
        else:
            for key in totals:
                totals[key] += stats[key]

        if batch_idx == 0:
            fg_frac = ppg_out["foreground"].float().mean().item()
            print()
            print(
                f"Foreground fraction (all classes, batch 0): "
                f"{fg_frac:.4f}"
            )

    # ---------------------------------------------------------
    # Report
    # ---------------------------------------------------------

    num_images = min(
        args.num_batches * args.batch_size,
        len(dataset),
    )

    def ratio(a, b):
        return a / b if b > 0 else float("nan")

    recall = ratio(totals["gt_classes_prompted"], totals["gt_classes"])
    precision = ratio(
        totals["prompted_classes_present"],
        totals["prompted_classes"],
    )
    hit_rate = ratio(totals["point_hits"], totals["valid_points"])
    random_rate = ratio(totals["random_hits"], totals["valid_points"])

    print()
    print("-" * 70)
    print(f"Diagnostics over {num_images} val images")
    print("-" * 70)
    print(f"Prompted classes / image : "
          f"{totals['prompted_classes'] / num_images:.2f}")
    print(f"Valid points / image     : "
          f"{totals['valid_points'] / num_images:.2f}")
    print(f"Class recall  (area>={args.min_area:.0%}): {recall:.3f}")
    print(f"Class precision          : {precision:.3f}")
    print(f"Point hit rate           : {hit_rate:.3f}")
    print(f"Random-point baseline    : {random_rate:.3f}")
    print()
    print(f"PPG time / batch         : "
          f"{1000 * ppg_time / args.num_batches:.1f} ms")
    print(f"Prompt encoder / batch   : "
          f"{1000 * bridge_time / args.num_batches:.1f} ms")
    print(f"Peak GPU memory          : "
          f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GB")

    if totals["valid_points"] == 0:
        print()
        print("WARNING: no valid pseudo points at all. "
              "Lower --alpha or raise --temperature.")
    elif hit_rate <= random_rate:
        print()
        print("WARNING: point hit rate is not above the random "
              "baseline. Check the correlation maps and PPG settings.")

    print()
    print("=" * 70)
    print("CLIP -> PPG -> SAM PROMPT ENCODER: PASS")
    print("=" * 70)


if __name__ == "__main__":
    main()
