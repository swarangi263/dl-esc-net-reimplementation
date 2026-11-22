"""
Save per-image predictions for the qualitative figure.

For the first --num-images images of a benchmark, saves one compressed
.npz per image with

    image   uint8 [H, W, 3]   the input image (max side --max-side)
    gt      int16 [H, W]      ground truth (ignore = -1)
    pred    int16 [H, W]      ESC-Net prediction (same inference as
                              evaluate.py; --sliding-window for CAT-Seg's)
    corr    int16 [H, W]      argmax of the CLIP correlation C_v&l of the
                              same checkpoint (no ESC blocks, no decoder)

and scores.json with the class names and, per image, the mIoU of both
predictions over the classes in its ground truth (used to pick examples).
Render the figure locally with scripts/make_qualitative_figure.py.

Usage:
    python scripts/predict_masks.py --checkpoint runs/<name>/best.pth \
        --benchmark a150 --data-root data/eval --out-dir qualitative \
        --num-images 200 --sliding-window --fp32
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from datasets.benchmarks import BENCHMARKS, build_benchmark
from datasets.transforms import CLIP_MEAN, CLIP_STD
from evaluate import build_loader, sliding_window_predict
from models import ESCNet


def per_image_miou(pred, gt, ignore_index):
    """mIoU over the classes present in the ground truth."""
    valid = gt != ignore_index
    ious = []
    for c in torch.unique(gt[valid]).tolist():
        p, g = (pred == c) & valid, (gt == c)
        union = (p | g).sum().item()
        ious.append((p & g).sum().item() / union)
    return float(np.mean(ious)) if ious else float("nan")


def to_display(image, gt, pred, corr, max_side, ignore_index):
    """Denormalise the image and downsample everything to max_side."""
    height, width = gt.shape
    scale = min(1.0, max_side / max(height, width))
    size = (max(1, round(height * scale)), max(1, round(width * scale)))

    mean = torch.tensor(CLIP_MEAN, device=image.device).view(3, 1, 1)
    std = torch.tensor(CLIP_STD, device=image.device).view(3, 1, 1)
    rgb = (image[0].float() * std + mean).clamp(0, 1)
    rgb = F.interpolate(rgb[None], size=size, mode="bilinear",
                        align_corners=False, antialias=True)[0]
    rgb = (rgb.permute(1, 2, 0) * 255).round().byte().cpu().numpy()

    gt_small = gt.clone().long()
    gt_small[gt == ignore_index] = -1
    gt_small = F.interpolate(gt_small[None, None].float(), size=size,
                             mode="nearest")[0, 0].short().cpu().numpy()

    def small(x):
        return F.interpolate(x[None, None].float(), size=size,
                             mode="nearest")[0, 0].short().cpu().numpy()

    return rgb, gt_small, small(pred), small(corr)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--benchmark", type=str, default="a150",
                        choices=["coco"] + [b for b in BENCHMARKS
                                            if b != "pas20b"])
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--num-images", type=int, default=200)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--max-side", type=int, default=512)
    parser.add_argument("--sliding-window", action="store_true")
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--class-chunk-size", type=int, default=None)
    return parser.parse_args()


@torch.no_grad()
def main():
    args = parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu",
                            weights_only=True)
    config = checkpoint["config"]
    if args.class_chunk_size is not None:
        config["esc"]["class_chunk_size"] = args.class_chunk_size

    model = ESCNet.from_config(config, device="cuda", sam_pretrained=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    benchmark = build_benchmark(args.benchmark, args.data_root)
    class_names = benchmark["class_names"]
    ignore_index = benchmark["ignore_index"]

    dataset = benchmark["dataset"]
    end = min(len(dataset), args.start + args.num_images)
    loader = build_loader(torch.utils.data.Subset(dataset,
                                                  range(args.start, end)))

    out_dir = Path(args.out_dir) / args.benchmark
    out_dir.mkdir(parents=True, exist_ok=True)

    amp = config["train"]["amp_bf16"] and not args.fp32
    size = (model.image_size, model.image_size)

    print(f"Checkpoint: {args.checkpoint} (iteration "
          f"{checkpoint['iteration']}), {args.benchmark} images "
          f"{args.start}..{end - 1}, "
          f"{'sliding window' if args.sliding_window else 'single pass'}, "
          f"bf16={amp}")

    scores = []

    for batch in loader:
        image = batch["image"].cuda()
        gt = batch["mask"][0].cuda().long()
        image_id = batch["image_id"][0]

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            if args.sliding_window:
                pred = sliding_window_predict(model, image, class_names,
                                              gt.shape)[0]
            else:
                pred = model.predict(
                    F.interpolate(image, size=size, mode="bicubic",
                                  align_corners=False, antialias=True),
                    class_names, output_size=gt.shape,
                )[0]

            corr = model.encode(
                F.interpolate(image, size=size, mode="bicubic",
                              align_corners=False, antialias=True),
                class_names,
            )["correlation"]
            corr = F.interpolate(corr.float(), size=gt.shape,
                                 mode="bilinear",
                                 align_corners=False).argmax(dim=1)[0]

        entry = {
            "id": image_id,
            "miou_pred": per_image_miou(pred, gt, ignore_index),
            "miou_corr": per_image_miou(corr, gt, ignore_index),
            "num_classes": int(torch.unique(gt[gt != ignore_index]).numel()),
        }
        scores.append(entry)

        rgb, gt_s, pred_s, corr_s = to_display(
            image, gt, pred, corr, args.max_side, ignore_index)
        np.savez_compressed(out_dir / f"{image_id}.npz", image=rgb, gt=gt_s,
                            pred=pred_s, corr=corr_s)

        print(f"{image_id}: ours {100 * entry['miou_pred']:5.1f}  "
              f"corr {100 * entry['miou_corr']:5.1f}  "
              f"classes {entry['num_classes']}", flush=True)

    with open(out_dir / "scores.json", "w") as f:
        json.dump({"benchmark": args.benchmark, "class_names": class_names,
                   "checkpoint": args.checkpoint,
                   "sliding_window": args.sliding_window,
                   "images": scores}, f, indent=1)

    print(f"Saved {len(scores)} images to {out_dir}")


if __name__ == "__main__":
    main()
