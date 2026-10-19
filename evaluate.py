"""
mIoU evaluation for ESC-Net (paper Sec. 4.2).

Each image is fed at the model input size (336), the logits are
resized to the ORIGINAL label resolution and arg-maxed, and one
confusion matrix is accumulated over the whole dataset (label 255
ignored). IoU per class = TP / (TP + FP + FN); mIoU is the mean over
classes that occur in the labels or the predictions.

Currently evaluates COCO-Stuff val2017 (171 classes). The paper's
zero-shot benchmarks (ADE20K, PASCAL-Context, PASCAL-VOC) need their
own datasets and class names; evaluate() works for any of them.

Usage:
    python evaluate.py --checkpoint runs/<name>/best.pth \
        --data-root data/coco_stuff164k
"""

import argparse

import torch
from torch.utils.data import Subset

from datasets.build import build_coco_stuff_dataset, build_dataloader
from datasets.coco_stuff_labels import IGNORE_INDEX, TRAIN_CLASS_NAMES
from models import ESCNet


def build_val_loader(data_root, image_size, max_images=None, num_workers=4):
    """
    COCO-Stuff val2017 with masks at their original resolution.
    Batch size 1, because image sizes differ.
    """

    dataset = build_coco_stuff_dataset(
        image_dir=f"{data_root}/images/val2017",
        mask_dir=f"{data_root}/annotations/val2017",
        image_size=image_size,
        resize_mask=False,
    )

    if max_images is not None:
        dataset = Subset(dataset, range(min(max_images, len(dataset))))

    return build_dataloader(
        dataset,
        batch_size=1,
        num_workers=num_workers,
        shuffle=False,
    )


@torch.no_grad()
def evaluate(model, loader, class_names, amp_bf16=False):
    """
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
    num_classes = len(class_names)

    confusion = torch.zeros(
        num_classes * num_classes, dtype=torch.long, device=device,
    )

    for batch in loader:

        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=amp_bf16,
        ):
            pred = model.predict(
                images, class_names, output_size=masks.shape[-2:],
            )

        valid = masks != IGNORE_INDEX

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

    return {
        "miou": torch.nanmean(iou).item(),
        "iou": iou.tolist(),
    }


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument("--checkpoint", type=str, required=True,
                        help="best.pth or last.pth written by train.py")
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--max-images", type=int, default=None,
                        help="Evaluate the first N val images (default: all 5000).")
    parser.add_argument("--num-workers", type=int, default=4)

    return parser.parse_args()


def main():

    args = parse_args()

    checkpoint = torch.load(
        args.checkpoint, map_location="cpu", weights_only=True,
    )

    # The checkpoint stores the config it was trained with, so the
    # architecture always matches. All weights (incl. SAM) come from
    # the checkpoint, so the SAM file is not needed here.
    config = checkpoint["config"]

    model = ESCNet.from_config(config, device="cuda", sam_pretrained=False)
    model.load_state_dict(checkpoint["model"])

    loader = build_val_loader(
        args.data_root,
        config["data"]["image_size"],
        max_images=args.max_images,
        num_workers=args.num_workers,
    )

    result = evaluate(
        model, loader, TRAIN_CLASS_NAMES,
        amp_bf16=config["train"]["amp_bf16"],
    )

    print(f"Checkpoint: {args.checkpoint} "
          f"(iteration {checkpoint['iteration']})")
    print(f"Images:     {len(loader.dataset)}")
    print()

    for name, iou in zip(TRAIN_CLASS_NAMES, result["iou"]):
        print(f"  {name:24s} {100 * iou:6.2f}")

    print()
    print(f"mIoU: {100 * result['miou']:.2f}")


if __name__ == "__main__":
    main()
