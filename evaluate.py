"""
mIoU evaluation for ESC-Net (paper Sec. 4.2).

Images come at their original size. By default each one is resized to
the model input size (336) and the logits are resized back to the
ORIGINAL label resolution and arg-maxed. --sliding-window uses
CAT-Seg's test-time inference instead (see sliding_window_predict).
One confusion matrix is accumulated over the whole dataset (ignore
label skipped). IoU per class = TP / (TP + FP + FN); mIoU is the mean
over classes that occur in the labels or the predictions.

Benchmarks: COCO-Stuff val2017 (171 classes, the training classes) and
the paper's zero-shot benchmarks A-847, PC-459, A-150, PC-59, PAS-20,
PAS-20b (datasets/benchmarks.py; data preparation in docs/SETUP.md Section 5).

Usage:
    python evaluate.py --checkpoint runs/<name>/best.pth --benchmark coco \
        --data-root data/coco_stuff164k
    python evaluate.py --checkpoint runs/<name>/best.pth --benchmark all \
        --data-root data/eval
"""

import argparse

import torch
import torch.nn.functional as F
from torch.utils.data import Subset

from datasets.benchmarks import (
    BENCHMARKS,
    benchmark_available,
    build_benchmark,
)
from datasets.build import build_dataloader
from models import ESCNet


def build_loader(dataset, max_images=None, num_workers=4):
    """
    Batch size 1, because image sizes differ.
    """

    if max_images is not None:
        dataset = Subset(dataset, range(min(max_images, len(dataset))))

    return build_dataloader(
        dataset, batch_size=1, num_workers=num_workers, shuffle=False
    )


def build_val_loader(data_root, max_images=None, num_workers=4):
    """
    COCO-Stuff val2017 at the original resolution (used by train.py).
    """

    return build_loader(
        build_benchmark("coco", data_root)["dataset"],
        max_images=max_images,
        num_workers=num_workers,
    )


def sliding_window_predict(
    model,
    image,
    class_names,
    output_size,
    kernel=384,
    stride=256,
    window_size=640,
):
    """
    CAT-Seg's test-time inference (TEST.SLIDING_WINDOW), as in its
    eval.sh: the image is resized to 640x640 and cut into 2x2 crops
    of 384 (stride 256), plus the whole image as a fifth input. Every
    input is resized to the model input size. The crop scores
    (sigmoid) are averaged where crops overlap, then averaged with the
    whole-image scores and resized to the label size.
    """

    size = (model.image_size, model.image_size)
    window = (window_size, window_size)

    crops = F.unfold(
        F.interpolate(
            image, size=window, mode="bilinear", align_corners=False
        ),
        kernel,
        stride=stride,
    )
    crops = crops.transpose(1, 2).reshape(-1, 3, kernel, kernel)

    whole = F.interpolate(
        image, size=(kernel, kernel), mode="bilinear", align_corners=False
    )

    inputs = F.interpolate(
        torch.cat([crops, whole]),
        size=size,
        mode="bilinear",
        align_corners=False,
    )

    logits = model(inputs, class_names)["logits"].float()
    scores = F.interpolate(
        logits, size=(kernel, kernel), mode="bilinear", align_corners=False
    ).sigmoid()

    whole_scores = F.interpolate(
        scores[-1:], size=window, mode="bilinear", align_corners=False
    )

    # [crops, Nc, k, k] -> [1, Nc*k*k, crops] for fold.
    crop_scores = scores[:-1].flatten(1).T.unsqueeze(0)
    overlap = F.fold(
        F.unfold(
            torch.ones(1, 1, *window, device=image.device),
            kernel,
            stride=stride,
        ),
        window,
        kernel,
        stride=stride,
    )
    crop_scores = F.fold(crop_scores, window, kernel, stride=stride) / overlap

    scores = (crop_scores + whole_scores) / 2

    return F.interpolate(
        scores, size=output_size, mode="bilinear", align_corners=False
    ).argmax(dim=1)


@torch.no_grad()
def evaluate(
    model,
    loader,
    class_names,
    amp_bf16=False,
    ignore_index=255,
    background_index=None,
    sliding_window=False,
):
    """
    background_index: PAS-20b. Classes >= background_index are
    background prompts; their predictions count as class
    background_index, and IoU is over background_index + 1 classes.

    Returns
    -------
    dict
        miou  float
        iou   list of per-class IoU (nan: class absent from labels
              and predictions)
    """

    was_training = model.training
    model.eval()

    device = next(model.parameters()).device
    num_classes = (
        len(class_names) if background_index is None else background_index + 1
    )
    size = (model.image_size, model.image_size)

    confusion = torch.zeros(
        num_classes * num_classes, dtype=torch.long, device=device
    )

    for batch in loader:

        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=amp_bf16
        ):
            if sliding_window:
                pred = sliding_window_predict(
                    model, images, class_names, masks.shape[-2:]
                )
            else:
                pred = model.predict(
                    F.interpolate(
                        images,
                        size=size,
                        mode="bicubic",
                        align_corners=False,
                        antialias=True,
                    ),
                    class_names,
                    output_size=masks.shape[-2:],
                )

        if background_index is not None:
            pred = pred.clamp(max=background_index)

        valid = masks != ignore_index

        # Rows: label, columns: prediction.
        confusion += torch.bincount(
            masks[valid] * num_classes + pred[valid],
            minlength=num_classes * num_classes,
        )

    confusion = confusion.view(num_classes, num_classes).double()

    true_positive = confusion.diag()
    union = confusion.sum(0) + confusion.sum(1) - true_positive

    iou = true_positive / union

    model.train(was_training)

    return {"miou": torch.nanmean(iou).item(), "iou": iou.tolist()}


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="best.pth or last.pth written by train.py",
    )
    parser.add_argument(
        "--benchmark",
        type=str,
        default="coco",
        choices=["coco", *BENCHMARKS, "all"],
        help="all = the six zero-shot benchmarks (missing ones are skipped).",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        required=True,
        help="COCO-Stuff root for coco, else the eval data root (data/eval).",
    )
    parser.add_argument(
        "--sliding-window",
        action="store_true",
        help="CAT-Seg's sliding-window inference instead of one 336 pass.",
    )
    parser.add_argument(
        "--class-chunk-size",
        type=int,
        default=None,
        help="Override esc.class_chunk_size (e.g. 64 for A-847 / PC-459 "
        "if memory runs out).",
    )
    parser.add_argument(
        "--fp32",
        action="store_true",
        help="Disable bf16 autocast even if the checkpoint trained with it.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Evaluate the first N images of each benchmark (default: all).",
    )
    parser.add_argument(
        "--bypass",
        type=str,
        default=None,
        choices=["no_prompts", "no_sam"],
        help="Diagnostic: no_prompts zeroes the PPG prompts before the SAM "
        "blocks; no_sam skips the SAM blocks (F'_v = F_v).",
    )
    parser.add_argument("--num-workers", type=int, default=4)

    return parser.parse_args()


def main():

    args = parse_args()

    checkpoint = torch.load(
        args.checkpoint, map_location="cpu", weights_only=True
    )

    # The checkpoint stores the config it was trained with, so the
    # architecture always matches. All weights (incl. SAM) come from
    # the checkpoint, so the SAM file is not needed here.
    config = checkpoint["config"]

    if args.class_chunk_size is not None:
        config["esc"]["class_chunk_size"] = args.class_chunk_size

    model = ESCNet.from_config(config, device="cuda", sam_pretrained=False)
    model.load_state_dict(checkpoint["model"])
    model.sam_bypass = args.bypass

    names = list(BENCHMARKS) if args.benchmark == "all" else [args.benchmark]

    print(
        f"Checkpoint: {args.checkpoint} "
        f"(iteration {checkpoint['iteration']})"
    )
    print(
        f"Inference:  {'sliding window' if args.sliding_window else 'single pass'}, "
        f"bf16={config['train']['amp_bf16'] and not args.fp32}, "
        f"SAM bypass={args.bypass}"
    )

    results = {}

    for name in names:

        if not benchmark_available(name, args.data_root):
            print(f"\n{name}: not found under {args.data_root}, skipped")
            continue

        benchmark = build_benchmark(name, args.data_root)
        loader = build_loader(
            benchmark["dataset"],
            max_images=args.max_images,
            num_workers=args.num_workers,
        )

        result = evaluate(
            model,
            loader,
            benchmark["class_names"],
            amp_bf16=config["train"]["amp_bf16"] and not args.fp32,
            ignore_index=benchmark["ignore_index"],
            background_index=benchmark["background_index"],
            sliding_window=args.sliding_window,
        )

        class_names = benchmark["class_names"]
        if benchmark["background_index"] is not None:
            class_names = class_names[: benchmark["background_index"]] + [
                "background"
            ]

        print(f"\n{name}: {len(loader.dataset)} images")
        for class_name, iou in zip(class_names, result["iou"]):
            print(f"  {class_name:24s} {100 * iou:6.2f}")
        print(f"{name} mIoU: {100 * result['miou']:.2f}", flush=True)

        results[name] = result["miou"]

    print("\nSummary (mIoU)")
    for name, miou in results.items():
        print(f"  {name:8s} {100 * miou:6.2f}")


if __name__ == "__main__":
    main()
