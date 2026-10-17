"""
Real-data integration test for ESC-Net, stage by stage.

    --stage sam    COCO-Stuff -> CLIP -> C_v&l -> PPG -> SAM prompt
                   encoder -> SAM block            (paper up to 3.4)

    --stage vlf    ... -> SAM block -> VLF, all N ESC blocks
                                                   (paper up to 3.5)

    --stage full   ... -> mask decoder -> logits, plus a backward pass
                   and a few optimizer steps on one batch
                                                   (paper up to 3.6)

The model is built from configs/escnet.yaml (paper values), with
command-line overrides for the backbone and checkpoint.

Hard checks (assertions): shapes, finite values, SAM weights loaded,
zero-initialised correlation heads, gradients in every parameter
group, prediction shape.

Diagnostics (printed): relative change of F_v made by each SAM block,
parameter counts vs. the paper (Table 4: 451.3M), timing, peak GPU
memory, and for --stage full the loss over a few optimizer steps on a
single batch (it should go down).

The paper does not state its training loss. The loss used here
(per-pixel cross-entropy over the candidate classes, ignore 255) is
only a smoke test that gradients flow and the model can fit a batch.
"""

import argparse
import time

import torch
import torch.nn.functional as F
import yaml

from datasets.build import (
    build_coco_stuff_dataset,
    build_dataloader,
)
from datasets.coco_stuff_labels import (
    TRAIN_CLASS_NAMES,
    NUM_CLASSES,
    IGNORE_INDEX,
)

from models import ESCNet


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--config", type=str, default="configs/escnet.yaml")
    parser.add_argument(
        "--stage",
        type=str,
        default="full",
        choices=["sam", "vlf", "full"],
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override clip.backbone from the config "
             "(e.g. ViT-B/16 for a lighter run).",
    )
    parser.add_argument(
        "--sam-checkpoint",
        type=str,
        default=None,
        help="Override sam.checkpoint from the config.",
    )
    parser.add_argument(
        "--sam-rand-init",
        action="store_true",
        help="Randomly initialised SAM blocks (Table 2 (b) ablation).",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument(
        "--overfit-steps",
        type=int,
        default=5,
        help="--stage full: optimizer steps on one batch.",
    )

    return parser.parse_args()


def assert_shape(name, tensor, shape):

    print(f"{name:26s}: {tuple(tensor.shape)}")

    assert tuple(tensor.shape) == tuple(shape), (
        f"{name}: expected {tuple(shape)}, got {tuple(tensor.shape)}"
    )

    if tensor.is_floating_point():
        assert torch.isfinite(tensor).all(), f"{name} has non-finite values"


def relative_change(new, old):
    return ((new - old).norm() / old.norm().clamp(min=1e-12)).item()


def segmentation_loss(logits, masks):
    """
    Smoke-test loss: per-pixel cross-entropy over the Nc classes at
    input resolution. NOT specified by the paper.
    """

    logits = F.interpolate(
        logits,
        size=masks.shape[-2:],
        mode="bilinear",
        align_corners=False,
    )

    return F.cross_entropy(
        logits,
        masks,
        ignore_index=IGNORE_INDEX,
    )


def count_parameters(model):

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    groups = {
        group["name"]: sum(p.numel() for p in group["params"])
        for group in model.parameter_groups()
    }

    clip_total = sum(p.numel() for p in model.clip_encoder.parameters())

    return total, trainable, groups, clip_total


def main():

    args = parse_args()

    print("=" * 70)
    print(f"ESC-Net Pipeline Test (stage: {args.stage})")
    print("=" * 70)

    assert torch.cuda.is_available()

    device = torch.device("cuda")

    with open(args.config) as f:
        config = yaml.safe_load(f)

    overrides = {}

    if args.model is not None:
        overrides["clip_model"] = args.model

    if args.sam_checkpoint is not None:
        overrides["sam_checkpoint"] = args.sam_checkpoint

    if args.sam_rand_init:
        overrides["sam_pretrained"] = False

    print()
    print("GPU:", torch.cuda.get_device_name(0))
    print("Config:", args.config)
    print("Overrides:", overrides or "none")

    # ---------------------------------------------------------
    # Model
    # ---------------------------------------------------------

    start = time.perf_counter()

    model = ESCNet.from_config(config, device="cuda", **overrides)

    print()
    print(f"Model built in {time.perf_counter() - start:.1f} s")
    print("Backbone:", config["clip"]["backbone"]
          if args.model is None else args.model)
    print("ESC blocks:", model.num_blocks)
    print("Feature grid:", model.grid_size)
    print("CLIP skip layers:", model.skip_layers)

    # SAM weights
    if not args.sam_rand_init:

        expected_pe = len(model.prompt_encoder.prompt_encoder.state_dict())

        print(
            f"SAM prompt encoder: loaded "
            f"{model.prompt_encoder.num_loaded_tensors}/{expected_pe}"
        )

        assert model.prompt_encoder.num_loaded_tensors == expected_pe

        for index, block in enumerate(model.sam_blocks):

            expected = len(block.two_way.state_dict())

            print(
                f"SAM block {index + 1} (from SAM layer "
                f"{block.sam_layer_index}): loaded "
                f"{block.num_loaded_tensors}/{expected}"
            )

            assert block.num_loaded_tensors == expected

    for index, head in enumerate(model.correlation_heads):
        assert head.weight.abs().sum() == 0 and head.bias.abs().sum() == 0, (
            f"correlation head {index} is not zero-initialised"
        )

    total, trainable, groups, clip_total = count_parameters(model)

    print()
    print(f"Parameters total          : {total / 1e6:.1f} M "
          f"(paper Table 4: 451.3 M)")
    print(f"  of which CLIP           : {clip_total / 1e6:.1f} M")
    print(f"  trainable               : {trainable / 1e6:.1f} M")
    print(f"  lr 2e-6 group (CLIP+SAM): {groups['pretrained'] / 1e6:.2f} M")
    print(f"  lr 2e-4 group (new)     : {groups['new'] / 1e6:.2f} M")

    # ---------------------------------------------------------
    # Data
    # ---------------------------------------------------------

    dataset = build_coco_stuff_dataset(
        image_dir=f"{args.data_root}/images/val2017",
        mask_dir=f"{args.data_root}/annotations/val2017",
        image_size=model.image_size,
    )

    loader = build_dataloader(
        dataset=dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
    )

    batch = next(iter(loader))

    images = batch["image"].to(device, non_blocking=True)
    masks = batch["mask"].to(device, non_blocking=True)

    B = images.shape[0]
    N = NUM_CLASSES
    C = model.dim
    H = W = model.grid_size
    K = model.ppg.num_objects

    torch.cuda.reset_peak_memory_stats()

    # ---------------------------------------------------------
    # Stages sam / vlf (no gradients)
    # ---------------------------------------------------------

    if args.stage in ("sam", "vlf"):

        model.eval()

        print()

        with torch.no_grad():

            torch.cuda.synchronize()
            start = time.perf_counter()

            encoded = model.encode(images, TRAIN_CLASS_NAMES)

            F_v = encoded["vision_features"]
            F_l = encoded["text_features"]
            C_vl = encoded["correlation"]

            assert_shape("F_v", F_v, (B, C, H, W))
            assert_shape("F_l", F_l, (N, C))
            assert_shape("C_v&l", C_vl, (B, N, H, W))

            for skip, layer in zip(encoded["skips"], model.skip_layers):
                assert_shape(
                    f"CLIP layer {layer} (skip)",
                    skip,
                    (B, model.clip_encoder.vision_width, H, W),
                )

            for index in range(model.num_blocks):

                print()
                print(f"--- ESC block {index + 1} ---")

                out = model.esc_block(
                    index,
                    F_v,
                    C_vl,
                    F_l,
                    stop_after_sam=(args.stage == "sam"),
                )

                prompts = out["prompts"]

                assert_shape(
                    "PPG points", out["ppg"]["points"], (B, N, K, 2),
                )
                assert_shape(
                    "P_sparse", prompts["sparse"], (B, N, K + 1, 256),
                )
                assert_shape(
                    "P_dense", prompts["dense"], (B, N, 256, H, W),
                )
                assert_shape(
                    "F'_v (SAM block)", out["vision_features"], (B, C, H, W),
                )

                print(
                    f"{'prompted classes / image':26s}: "
                    f"{out['ppg']['valid'].any(-1).sum().item() / B:.1f}"
                )
                print(
                    f"{'||F_v - F_v_prev|| / ||F_v||':26s}: "
                    f"{relative_change(out['vision_features'], F_v):.3f}"
                )

                if args.stage == "vlf":

                    assert_shape(
                        "C'_v&l (VLF)",
                        out["correlation_embedding"],
                        (B, N, C, H, W),
                    )

                    if out["next_correlation"] is not None:

                        assert_shape(
                            "next C_v&l",
                            out["next_correlation"],
                            (B, N, H, W),
                        )

                        # Zero-initialised head: unchanged at init.
                        assert torch.allclose(
                            out["next_correlation"], C_vl,
                        ), "next C_v&l should equal C_v&l at init"

                        print(
                            f"{'next C_v&l == C_v&l (init)':26s}: yes"
                        )

                        C_vl = out["next_correlation"]

                F_v = out["vision_features"]

            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start

    # ---------------------------------------------------------
    # Stage full: forward + backward + a few optimizer steps
    # ---------------------------------------------------------

    else:

        model.train()

        print()

        torch.cuda.synchronize()
        start = time.perf_counter()

        outputs = model(images, TRAIN_CLASS_NAMES)

        logits = outputs["logits"]

        assert_shape("logits (decoder)", logits, (B, N, 4 * H, 4 * W))

        assert len(outputs["correlations"]) == model.num_blocks

        for index, C_i in enumerate(outputs["correlations"]):
            assert_shape(f"C_v&l into block {index + 1}", C_i, (B, N, H, W))

        loss = segmentation_loss(logits, masks)

        print(f"{'loss (smoke test)':26s}: {loss.item():.4f}")

        assert torch.isfinite(loss)

        loss.backward()

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        # Every parameter group must receive gradients.
        def has_grad(params):
            return any(
                p.grad is not None and p.grad.abs().sum() > 0
                for p in params
            )

        named_groups = {
            "CLIP attention (lr 2e-6)": [
                p for p in model.clip_encoder.parameters() if p.requires_grad
            ],
            "SAM prompt encoder (lr 2e-6)": list(
                model.prompt_encoder.parameters()
            ),
            "VLF blocks (lr 2e-4)": list(model.vlf_blocks.parameters()),
            "correlation heads (lr 2e-4)": list(
                model.correlation_heads.parameters()
            ),
            "mask decoder (lr 2e-4)": list(model.decoder.parameters()),
        }

        for index, block in enumerate(model.sam_blocks):
            named_groups[f"SAM block {index + 1} two-way (lr 2e-6)"] = list(
                block.two_way.parameters()
            )
            named_groups[f"SAM block {index + 1} proj/fuse (lr 2e-4)"] = (
                list(block.proj_in.parameters())
                + list(block.fuse.parameters())
            )

        print()

        for name, params in named_groups.items():

            ok = has_grad(params)

            print(f"  grad {'ok ' if ok else 'MISSING'} {name}")

            assert ok, f"no gradient reached {name}"

        for p in model.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), "non-finite gradient"

        # Prediction API
        with torch.no_grad():
            prediction = model.predict(images, TRAIN_CLASS_NAMES)

        print()
        assert_shape("predict()", prediction, (B, *images.shape[-2:]))

        # A few optimizer steps on the same batch (paper optimizer).
        if args.overfit_steps > 0:

            optimizer = model.build_optimizer(
                lr_pretrained=config["optimizer"]["lr_pretrained"],
                lr_new=config["optimizer"]["lr_new"],
            )

            losses = []

            for _ in range(args.overfit_steps):

                optimizer.zero_grad(set_to_none=True)

                step_loss = segmentation_loss(
                    model(images, TRAIN_CLASS_NAMES)["logits"],
                    masks,
                )

                step_loss.backward()
                optimizer.step()

                losses.append(step_loss.item())

            print()
            print(
                "Loss over optimizer steps on one batch: "
                + " -> ".join(f"{v:.3f}" for v in losses)
            )

            if losses[-1] >= losses[0]:
                print(
                    "WARNING: loss did not decrease on a single batch."
                )

    # ---------------------------------------------------------
    # Report
    # ---------------------------------------------------------

    print()
    print(f"Time ({args.stage}, first batch): {elapsed:.2f} s")
    print(
        f"Peak GPU memory: "
        f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GB"
    )

    print()
    print("=" * 70)
    print(f"ESC-NET PIPELINE ({args.stage.upper()}): PASS")
    print("=" * 70)


if __name__ == "__main__":
    main()
