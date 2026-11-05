"""
Zero-shot mIoU of the CLIP correlation map alone: argmax over classes
of C_v&l (Eq. 1), no ESC blocks, no decoder.

Runs twice: original CLIP, then the fine-tuned CLIP from a train.py
checkpoint. If the fine-tuned CLIP is clearly worse on classes that
are not COCO-Stuff classes, fine-tuning has hurt open vocabulary.

Usage:
    python scripts/eval_clip_correlation.py \
        --checkpoint runs/vitl14_b4_spatial/last.pth \
        --benchmark a150 --data-root data/eval
"""

import argparse
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from datasets.benchmarks import BENCHMARKS, build_benchmark
from datasets.coco_stuff_labels import TRAIN_CLASS_NAMES
from evaluate import build_loader, evaluate
from models.clip_encoder import ESCNetCLIPEncoder
from models.correlation import VisionLanguageCorrelation


class CorrelationOnly(nn.Module):
    """
    Exposes the interface evaluate() uses: image_size and predict().
    """

    def __init__(self, clip_encoder, image_size):
        super().__init__()

        self.clip_encoder = clip_encoder
        self.correlation = VisionLanguageCorrelation(normalize=True)
        self.image_size = image_size
        self.text_cache = {}

    def predict(self, images, class_names, output_size):

        key = tuple(class_names)
        if key not in self.text_cache:
            self.text_cache[key] = self.clip_encoder.encode_text(
                class_names, normalize=True,
            )

        F_v = self.clip_encoder.encode_image_spatial(images, normalize=True)
        correlation = self.correlation(F_v, self.text_cache[key])

        return F.interpolate(
            correlation, size=output_size, mode="bilinear", align_corners=False,
        ).argmax(dim=1)


def build_encoder(backbone, dense_last_layer, state=None):

    encoder = ESCNetCLIPEncoder(
        model_name=backbone, device="cuda", dense_last_layer=dense_last_layer,
    )
    encoder.model.float()

    if state is not None:
        encoder.load_state_dict(state)

    return encoder


def mean(values):

    values = [v for v in values if not math.isnan(v)]

    return 100 * sum(values) / len(values) if values else float("nan")


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--benchmark", type=str, default="a150", choices=list(BENCHMARKS))
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--dense-last-layer", action="store_true",
                        help="value-path last CLIP block (CAT-Seg dense CLIP)")
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    backbone = config["clip"]["backbone"]
    image_size = config["data"]["image_size"]

    prefix = "clip_encoder."
    finetuned_state = {
        k[len(prefix):]: v for k, v in checkpoint["model"].items() if k.startswith(prefix)
    }
    del checkpoint

    benchmark = build_benchmark(args.benchmark, args.data_root)
    class_names = benchmark["class_names"]
    loader = build_loader(benchmark["dataset"], args.max_images, args.num_workers)

    # Approximate seen / unseen split: exact name match with COCO-Stuff.
    coco = set(TRAIN_CLASS_NAMES)
    seen = [name in coco for name in class_names]

    print(f"Checkpoint: {args.checkpoint} ({backbone}), "
          f"dense last layer: {args.dense_last_layer}")
    print(f"{args.benchmark}: {len(loader.dataset)} images, "
          f"{sum(seen)} of {len(class_names)} class names are COCO-Stuff classes")

    results = {}

    for label, state in [("original", None), ("fine-tuned", finetuned_state)]:

        model = CorrelationOnly(
            build_encoder(backbone, args.dense_last_layer, state), image_size,
        )

        results[label] = evaluate(
            model, loader, class_names,
            ignore_index=benchmark["ignore_index"],
            background_index=benchmark["background_index"],
        )["iou"]

        del model
        torch.cuda.empty_cache()

    original, finetuned = results["original"], results["fine-tuned"]

    print(f"\n{'class':24s} {'COCO':>4s} {'orig':>6s} {'tuned':>6s} {'diff':>6s}")
    for name, is_seen, a, b in zip(class_names, seen, original, finetuned):
        print(f"{name:24s} {'yes' if is_seen else '':>4s} "
              f"{100 * a:6.2f} {100 * b:6.2f} {100 * (b - a):6.2f}")

    print("\nmIoU (%)          original  fine-tuned")
    for group, keep in [
        ("all classes", [True] * len(seen)),
        ("COCO classes", seen),
        ("non-COCO classes", [not s for s in seen]),
    ]:
        a = mean([v for v, k in zip(original, keep) if k])
        b = mean([v for v, k in zip(finetuned, keep) if k])
        print(f"  {group:16s} {a:8.2f}  {b:10.2f}")


if __name__ == "__main__":
    main()
