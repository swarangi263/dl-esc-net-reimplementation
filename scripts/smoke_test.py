"""
Smoke test for ESC-Net: one script for the module unit checks and a
full-model forward / backward pass.

    # Unit checks (PPG, SAM prompt encoder + block, VLF, mask decoder) on
    # synthetic tensors; CPU or GPU, no CLIP or dataset needed. SAM blocks
    # are randomly initialised unless --sam-checkpoint is given.
    python scripts/smoke_test.py

    # Plus the full model built from a config: SAM weights loaded,
    # zero-initialised correlation heads, output shapes, finite training
    # loss, gradients in every parameter group, predict(). Real COCO-Stuff
    # val images with --data-root (also checks the data loader), random
    # images otherwise.
    python scripts/smoke_test.py --full --config configs/escnet.yaml \
        --model ViT-B/16 --sam-checkpoint checkpoints/sam_vit_b_01ec64.pth \
        --data-root data/coco_stuff164k

Exits with an AssertionError on the first failed check.
"""

import argparse
import time

import torch
import yaml

from models import (
    MaskDecoder,
    PseudoPromptGenerator,
    SAMBlock,
    SAMPromptEncoderBridge,
    VisionLanguageFusion,
)
from models.sam_prompt import load_sam_checkpoint

GRID = 21
IMAGE_SIZE = 336
NUM_OBJECTS = 5


def check(condition, message):
    assert condition, f"FAIL: {message}"
    print(f"  ok  {message}")


def same(a, b, atol=1e-5):
    return torch.allclose(a, b, atol=atol, rtol=1e-4)


def grads(module):
    return [p.grad.clone() for p in module.parameters() if p.grad is not None]


def same_grads(a, b):
    # Chunking changes the float summation order. Tolerance relative to
    # each tensor's largest value, plus a floor for gradients that are
    # zero in theory (attention key biases) and only hold float noise.
    return len(a) == len(b) and all(
        (x - y).abs().max() <= 1e-4 * y.abs().max() + 1e-5
        for x, y in zip(a, b)
    )


# ---------------------------------------------------------------------
# PPG (paper Sec. 3.3) on a synthetic correlation map
# ---------------------------------------------------------------------

def synthetic_correlation(device):
    """
    [2, 4, 21, 21] at 0.20 background. Image 0: class 0 two separate
    3x3 blobs, class 1 a band of two rows, class 2 absent, class 3 two
    cells (fewer than N_o). Image 1: flat, no class stands out.
    """

    corr = torch.full((2, 4, GRID, GRID), 0.20, device=device)
    corr[0, 0, 3:6, 3:6] = 0.30
    corr[0, 0, 15:18, 15:18] = 0.30
    corr[0, 1, 0:2, :] = 0.30
    corr[0, 3, 10, 10] = 0.30
    corr[0, 3, 10, 12] = 0.30
    return corr


def test_ppg(device):
    print("PPG")

    corr = synthetic_correlation(device)
    out = PseudoPromptGenerator(
        num_objects=NUM_OBJECTS, image_size=IMAGE_SIZE,
    )(corr)

    B, N, K = 2, 4, NUM_OBJECTS
    check(tuple(out["points"].shape) == (B, N, K, 2), "points [B, Nc, K, 2]")
    check(tuple(out["masks"].shape) == (B, N, K, GRID, GRID),
          "masks [B, Nc, K, H, W]")

    valid = out["valid"]
    check(torch.equal(out["point_labels"] == 1, valid),
          "label 1 <=> valid region, else -1")
    check(not valid[0, 2].any() and out["masks"][0, 2].abs().sum() == 0,
          "absent class -> no points, empty masks")
    check(not valid[1].any(), "flat image -> no prompts")
    check(valid[0, 3].sum() == 2, "2-cell class -> 2 valid points")
    check(valid[0, 1].sum() == K, "large class -> all N_o points valid")

    # Points (x, y) in pixels -> grid cells (row, col)
    cells = (out["points"][0, 0][valid[0, 0]] / (IMAGE_SIZE / GRID)).long()
    rows, cols = cells[:, 1], cells[:, 0]
    check(((rows < 6) & (cols < 6)).any() and ((rows >= 15) & (cols >= 15)).any(),
          "two separate blobs -> a point on each")

    return corr, out


# ---------------------------------------------------------------------
# SAM prompt encoder + SAM block (paper Sec. 3.3, 3.4, Eq. 2)
# ---------------------------------------------------------------------

def test_sam(device, corr, ppg_out, sam_checkpoint):
    print("SAM prompt encoder + SAM block"
          + ("" if sam_checkpoint else " (random init)"))

    state = load_sam_checkpoint(sam_checkpoint) if sam_checkpoint else None

    bridge = SAMPromptEncoderBridge(
        feature_size=GRID, image_size=IMAGE_SIZE, checkpoint=state,
    ).to(device)
    prompts = bridge(ppg_out["points"], ppg_out["point_labels"],
                     ppg_out["masks"])

    B, N, K = 2, 4, NUM_OBJECTS
    check(tuple(prompts["sparse"].shape) == (B, N, K + 1, 256),
          "P_sparse [B, Nc, K+1, 256]")
    check(tuple(prompts["dense"].shape) == (B, N, 256, GRID, GRID),
          "P_dense [B, Nc, 256, H, W]")

    if state is not None:
        check(bridge.num_loaded_tensors
              == len(bridge.prompt_encoder.state_dict()),
              "prompt encoder: all SAM tensors loaded")

    C = 64
    F_v = torch.randn(B, C, GRID, GRID, device=device)
    args = (prompts["sparse"].detach(), prompts["dense"].detach(),
            prompts["dense_pe"].detach())

    def run(chunk, checkpointing=False):
        torch.manual_seed(0)
        block = SAMBlock(vision_dim=C, checkpoint=state,
                         class_chunk_size=chunk,
                         checkpoint_chunks=checkpointing).to(device).train()
        out = block(F_v, *args)
        out.square().sum().backward()
        return block, out.detach(), grads(block)

    block, ref, ref_grads = run(None)
    check(tuple(ref.shape) == (B, C, GRID, GRID), "F'_v [B, C, H, W]")

    if state is not None:
        check(block.num_loaded_tensors == len(block.two_way.state_dict()),
              "two-way block: all SAM tensors loaded")

    _, out, g = run(1, checkpointing=True)
    check(same(out, ref) and same_grads(g, ref_grads),
          "class chunks of 1 + checkpointing: same output and gradients")

    with torch.no_grad():
        perm = torch.tensor([2, 0, 3, 1], device=device)
        sparse, dense, dense_pe = args
        out = block(F_v, sparse[:, perm], dense[:, perm], dense_pe)
    check(same(out, ref), "independent of class order (class mean, Eq. 2)")

    with torch.no_grad():
        refined, per_class = block.forward_per_class(F_v, *args)
    check(tuple(per_class.shape) == (B, N, C, GRID, GRID) and same(refined, ref),
          "forward_per_class: per-class maps, same F'_v")

    block.class_chunk_size = 1
    with torch.no_grad():
        _, per_class_chunked = block.forward_per_class(F_v, *args)
    check(same(per_class_chunked, per_class),
          "forward_per_class: class chunks of 1, same maps")


# ---------------------------------------------------------------------
# VLF (paper Sec. 3.5, Fig. 4)
# ---------------------------------------------------------------------

def test_vlf(device):
    print("VLF")

    B, N, C, W = 2, 7, 96, 128
    T = torch.randn(N, C, device=device)

    for grid in (21, 24):   # 24: not a multiple of the 7x7 window
        corr = torch.randn(B, N, grid, grid, device=device)
        F_v = torch.randn(B, C, grid, grid, device=device)

        def run(chunk, checkpointing=False, shift=True):
            torch.manual_seed(0)
            vlf = VisionLanguageFusion(
                dim=W, vision_dim=C, text_dim=C, num_heads=2, shift=shift,
                class_chunk_size=chunk, checkpoint_chunks=checkpointing,
            ).to(device).train()
            out = vlf(corr, F_v, T)
            out.square().sum().backward()
            return vlf, out.detach(), grads(vlf)

        vlf, ref, ref_grads = run(None)
        check(tuple(ref.shape) == (B, N, W, grid, grid),
              f"{grid}x{grid}: C'_v&l [B, Nc, W, H, W]")

        _, out, g = run(3, checkpointing=True)
        check(same(out, ref) and same_grads(g, ref_grads),
              f"{grid}x{grid}: class chunks of 3 + checkpointing: "
              "same output and gradients")

    with torch.no_grad():
        perm = torch.randperm(N, device=device)
        out = vlf(corr[:, perm], F_v, T[perm])
    check(same(out, ref[:, perm]), "permuting classes permutes the output")

    with torch.no_grad():
        per_class = F_v.unsqueeze(1).expand(-1, N, -1, -1, -1)
        out = vlf(corr, per_class, T)
    check(same(out, ref), "per-class F'_v equal to the shared one: same output")


# ---------------------------------------------------------------------
# Mask decoder (paper Sec. 3.6)
# ---------------------------------------------------------------------

def test_decoder(device):
    print("Mask decoder")

    B, N, W, width = 2, 5, 64, 96

    for mode in ("bilinear", "catseg"):
        embedding = torch.randn(B, N, W, GRID, GRID, device=device)
        skips = [torch.randn(B, width, GRID, GRID, device=device)
                 for _ in range(2)]

        torch.manual_seed(0)
        decoder = MaskDecoder(in_dim=W, skip_in_dims=[width, width],
                              skip_upsample=mode, class_chunk_size=None,
                              ).to(device).eval()

        with torch.no_grad():
            ref = decoder(embedding, skips)
            check(tuple(ref.shape) == (B, N, 4 * GRID, 4 * GRID),
                  f"{mode}: logits [B, Nc, 4H, 4W]")

            decoder.class_chunk_size = 2
            check(same(decoder(embedding, skips), ref),
                  f"{mode}: class chunks of 2: same logits")

            changed = embedding.clone()
            changed[:, 0] += 1
            diff = (decoder(changed, skips) - ref).abs().amax(dim=(0, 2, 3))
            check(diff[0] > 0 and (diff[1:] == 0).all(),
                  f"{mode}: classes decoded independently")

            skips_changed = [s + 1 for s in skips]
            check(not same(decoder(embedding, skips_changed), ref),
                  f"{mode}: CLIP skips are used")


# ---------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------

def test_full(args):
    from datasets.build import build_coco_stuff_dataset, build_dataloader
    from datasets.coco_stuff_labels import IGNORE_INDEX, TRAIN_CLASS_NAMES
    from models import ESCNet
    from train import bce_loss

    print("Full model")

    assert torch.cuda.is_available(), "--full needs a GPU"

    with open(args.config) as f:
        config = yaml.safe_load(f)

    overrides = {}
    if args.model:
        overrides["clip_model"] = args.model
    if args.sam_checkpoint:
        overrides["sam_checkpoint"] = args.sam_checkpoint

    model = ESCNet.from_config(config, device="cuda", **overrides).train()

    if model.prompt_encoder.num_loaded_tensors:
        check(all(block.num_loaded_tensors == len(block.two_way.state_dict())
                  for block in model.sam_blocks)
              and model.prompt_encoder.num_loaded_tensors
              == len(model.prompt_encoder.prompt_encoder.state_dict()),
              "SAM prompt encoder and blocks: all tensors loaded")

    check(all(head.weight.abs().sum() == 0 and head.bias.abs().sum() == 0
              for head in model.correlation_heads),
          "correlation heads zero-initialised")

    total = sum(p.numel() for p in model.parameters())
    print(f"  parameters: {total / 1e6:.1f} M (paper Table 4: 451.3 M "
          "for ViT-L/14)")

    B = args.batch_size
    if args.data_root:
        dataset = build_coco_stuff_dataset(
            image_dir=f"{args.data_root}/images/val2017",
            mask_dir=f"{args.data_root}/annotations/val2017",
            image_size=model.image_size,
            augment=config["data"].get("augment", False),
            crop_size=config["data"].get("crop_size", 384),
        )
        batch = next(iter(build_dataloader(dataset=dataset, batch_size=B,
                                           num_workers=2, shuffle=False)))
        images, masks = batch["image"].cuda(), batch["mask"].cuda()
        labels = masks[masks != IGNORE_INDEX]
        check(images.shape[1:] == (3, model.image_size, model.image_size)
              and labels.min() >= 0 and labels.max() < len(TRAIN_CLASS_NAMES),
              f"data: images {tuple(images.shape)}, masks "
              f"{tuple(masks.shape)}, labels in 0..170 or ignore")
    else:
        images = torch.randn(B, 3, model.image_size, model.image_size,
                             device="cuda")
        masks = torch.randint(0, len(TRAIN_CLASS_NAMES),
                              (B, model.image_size, model.image_size),
                              device="cuda")

    N, H = len(TRAIN_CLASS_NAMES), model.grid_size
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()

    with torch.autocast("cuda", dtype=torch.bfloat16,
                        enabled=config["train"].get("amp_bf16", False)):
        outputs = model(images, TRAIN_CLASS_NAMES)
        loss = bce_loss(outputs["logits"], masks)

    check(tuple(outputs["logits"].shape) == (B, N, 4 * H, 4 * H),
          f"logits [B, {N}, {4 * H}, {4 * H}]")
    check(torch.isfinite(loss), f"training loss finite ({loss.item():.4f})")

    loss.backward()

    for group in model.parameter_groups():
        check(any(p.grad is not None and p.grad.abs().sum() > 0
                  for p in group["params"]),
              f"gradients reach the '{group['name']}' parameter group")
    check(all(torch.isfinite(p.grad).all()
              for p in model.parameters() if p.grad is not None),
          "all gradients finite")

    model.eval()
    with torch.no_grad():
        prediction = model.predict(images, TRAIN_CLASS_NAMES)
    check(tuple(prediction.shape) == (B, model.image_size, model.image_size),
          "predict(): [B, H_in, W_in]")

    with torch.no_grad():
        for mode in ("no_prompts", "no_sam"):
            model.sam_bypass = mode
            bypassed = model.predict(images, TRAIN_CLASS_NAMES)
            check(bypassed.shape == prediction.shape,
                  f"SAM bypass {mode}: predict() runs")
        model.sam_bypass = None
        same_pixels = (model.predict(images, TRAIN_CLASS_NAMES)
                       == prediction).float().mean().item()
    check(same_pixels > 0.999, "no bypass: prediction unchanged")

    print(f"  forward + backward: {time.perf_counter() - start:.1f} s, "
          f"peak memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sam-checkpoint", type=str, default=None)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--config", type=str, default="configs/escnet.yaml")
    parser.add_argument("--model", type=str, default=None,
                        help="Override clip.backbone, e.g. ViT-B/16.")
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    corr, ppg_out = test_ppg(device)
    test_sam(device, corr, ppg_out, args.sam_checkpoint)
    test_vlf(device)
    test_decoder(device)

    if args.full:
        test_full(args)

    print("\nSMOKE TEST: PASS")


if __name__ == "__main__":
    main()
