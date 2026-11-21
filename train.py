"""
ESC-Net training on COCO-Stuff (paper Sec. 4.1, 4.3).

From the paper: COCO-Stuff train2017 (171 classes), input 336 x 336,
AdamW with lr 2e-6 for CLIP + SAM and 2e-4 for the rest.

Not in the paper, following CAT-Seg (configs/escnet.yaml, train:):
80k iterations, batch 4, cosine decay, weight decay 1e-4, per-pixel
binary cross-entropy loss.

Single GPU. Writes to --output-dir:
    last.pth   every train.save_every iterations; training resumes
               from it automatically when the job is resubmitted
    best.pth   best COCO-Stuff val mIoU so far (train.eval_every)

Usage (short test run):
    python train.py --data-root data/coco_stuff164k \
        --output-dir runs/test_vitb16 --model ViT-B/16 --iterations 500
"""

import argparse
import math
import os
import time

import torch
import torch.nn.functional as F
import yaml

from datasets.build import build_coco_stuff_dataset, build_dataloader
from datasets.coco_stuff_labels import IGNORE_INDEX, TRAIN_CLASS_NAMES
from evaluate import build_val_loader, evaluate
from models import ESCNet


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument("--config", type=str, default="configs/escnet.yaml")
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)

    # Overrides of configs/escnet.yaml, e.g. for short test runs.
    parser.add_argument("--model", type=str, default=None,
                        help="CLIP backbone, e.g. ViT-B/16.")
    parser.add_argument("--sam-checkpoint", type=str, default=None)
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)

    return parser.parse_args()


def bce_loss(logits, masks):
    """
    Per-pixel binary cross-entropy over the Nc classes (CAT-Seg).

    logits [B, Nc, h, w] are upsampled to the label size [B, H, W];
    every (pixel, class) pair is a binary problem with target 1 for
    the labelled class. Pixels labelled 255 are ignored.
    """

    logits = F.interpolate(
        logits.float(),
        size=masks.shape[-2:],
        mode="bilinear",
        align_corners=False,
    )

    valid = masks != IGNORE_INDEX

    target = torch.zeros_like(logits).scatter_(
        1, masks.masked_fill(~valid, 0).unsqueeze(1), 1.0,
    )

    per_pixel = F.binary_cross_entropy_with_logits(
        logits, target, reduction="none",
    ).mean(dim=1)

    return (per_pixel * valid).sum() / valid.sum().clamp(min=1)


def save(path, **state):
    """
    Write to a temporary file first, so a job killed while saving
    does not leave a broken checkpoint behind.
    """

    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)


def main():

    args = parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    if args.model:
        config["clip"]["backbone"] = args.model
    if args.sam_checkpoint:
        config["sam"]["checkpoint"] = args.sam_checkpoint
    if args.iterations:
        config["train"]["iterations"] = args.iterations
    if args.batch_size:
        config["train"]["batch_size"] = args.batch_size

    train_cfg = config["train"]
    iterations = train_cfg["iterations"]
    amp_bf16 = train_cfg["amp_bf16"]

    torch.manual_seed(config["project"]["seed"])
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device("cuda")

    # -----------------------------------------------------------------
    # Model, optimizer, schedule
    # -----------------------------------------------------------------

    model = ESCNet.from_config(config, device="cuda")

    optimizer = torch.optim.AdamW(
        model.parameter_groups(
            lr_pretrained=config["optimizer"]["lr_pretrained"],
            lr_new=config["optimizer"]["lr_new"],
        ),
        weight_decay=config["optimizer"]["weight_decay"],
    )

    # Cosine decay to 0, applied to both learning rates.
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: 0.5 * (1.0 + math.cos(math.pi * step / iterations)),
    )

    start, best_miou = 0, -1.0

    last_path = os.path.join(args.output_dir, "last.pth")
    best_path = os.path.join(args.output_dir, "best.pth")

    if os.path.exists(last_path):

        state = torch.load(last_path, map_location="cpu", weights_only=True)

        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])

        start, best_miou = state["iteration"], state["best_miou"]

        print(f"Resumed from {last_path} at iteration {start}")

    # -----------------------------------------------------------------
    # Data
    # -----------------------------------------------------------------

    root = args.data_root
    image_size = config["data"]["image_size"]

    train_loader = build_dataloader(
        build_coco_stuff_dataset(
            image_dir=f"{root}/images/train2017",
            mask_dir=f"{root}/annotations/train2017",
            image_size=image_size,
            augment=config["data"].get("augment", False),
            crop_size=config["data"].get("crop_size", 384),
        ),
        batch_size=train_cfg["batch_size"],
        num_workers=train_cfg["num_workers"],
        shuffle=True,
        drop_last=True,
    )

    val_loader = build_val_loader(
        root,
        max_images=train_cfg["eval_images"],
        num_workers=train_cfg["num_workers"],
    )

    def endless(loader):
        while True:
            yield from loader

    batches = endless(train_loader)

    # -----------------------------------------------------------------
    # Training loop
    # -----------------------------------------------------------------

    print(
        f"Training {config['clip']['backbone']} for {iterations} "
        f"iterations, batch {train_cfg['batch_size']}, "
        f"bf16={amp_bf16}"
    )

    model.train()

    running_loss, tic = 0.0, time.time()

    for step in range(start + 1, iterations + 1):

        batch = next(batches)

        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp_bf16):
            logits = model(images, TRAIN_CLASS_NAMES)["logits"]

        loss = bce_loss(logits, masks)

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at iteration {step}.")

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), config["optimizer"]["grad_clip_norm"],
        )
        optimizer.step()
        scheduler.step()

        running_loss += loss.item()

        if step % train_cfg["log_every"] == 0:

            seconds = (time.time() - tic) / train_cfg["log_every"]

            print(
                f"iter {step:6d}/{iterations} | "
                f"loss {running_loss / train_cfg['log_every']:.4f} | "
                f"lr {optimizer.param_groups[1]['lr']:.2e} | "
                f"{seconds:.2f} s/it | "
                f"mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB",
                flush=True,
            )

            running_loss, tic = 0.0, time.time()

        if step % train_cfg["eval_every"] == 0 or step == iterations:

            # fp32: bf16 logits may be too coarse for the arg-max.
            miou = evaluate(
                model, val_loader, TRAIN_CLASS_NAMES, amp_bf16=False,
            )["miou"]

            print(
                f"iter {step:6d} | COCO-Stuff val mIoU "
                f"({len(val_loader.dataset)} images): {100 * miou:.2f}",
                flush=True,
            )

            if miou > best_miou:
                best_miou = miou
                save(
                    best_path,
                    model=model.state_dict(),
                    config=config,
                    iteration=step,
                    miou=miou,
                )

            tic = time.time()

        if step % train_cfg["save_every"] == 0 or step == iterations:
            save(
                last_path,
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),
                config=config,
                iteration=step,
                best_miou=best_miou,
            )

    print(f"Done. Best COCO-Stuff val mIoU: {100 * best_miou:.2f}")


if __name__ == "__main__":
    main()
