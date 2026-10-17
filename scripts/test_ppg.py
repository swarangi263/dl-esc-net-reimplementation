"""
Unit test for the ESC-Net Pseudo Prompt Generator and the SAM prompt
encoder bridge, using a synthetic correlation map.

No dataset or CLIP model is needed. Runs on GPU if available,
otherwise on CPU.

Synthetic input (B=2, Nc=4, 21x21, background correlation 0.20):

    batch 0:
        class 0 "two_blobs" : two separate 3x3 squares at 0.30
        class 1 "top_band"  : rows 0-1 at 0.30
        class 2 "absent"    : never higher than background
        class 3 "tiny"      : 2 cells at 0.30 (fewer cells than N_o)

    batch 1:
        flat 0.20 everywhere -> no class should get a prompt

Checks:
    - output shapes / dtypes / finiteness
    - absent classes produce only label -1 and empty masks
    - fewer foreground cells than N_o -> that many valid points
    - two separated objects -> at least one point on each
      (and exactly one each with N_o = 2)
    - every valid point lies inside its own region mask
    - regions are disjoint and their union equals the foreground
    - class softmax + alpha >= 0.5 -> classes never share a pixel
    - deterministic output
    - "spatial" softmax mode runs
    - SAM bridge shapes, padding / no-mask embeddings, gradients
    - optional: pretrained SAM checkpoint loads with strict=True
"""

import argparse

import torch

from models import (
    PseudoPromptGenerator,
    SAMPromptEncoderBridge,
)


GRID = 21
IMAGE_SIZE = 336
NUM_OBJECTS = 5

BLOB_A = (slice(3, 6), slice(3, 6))
BLOB_B = (slice(15, 18), slice(15, 18))
TINY_CELLS = [(10, 10), (10, 11)]


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--sam-checkpoint",
        type=str,
        default=None,
        help="Optional official SAM checkpoint to test weight loading.",
    )

    parser.add_argument(
        "--skip-sam",
        action="store_true",
        help="Skip the SAM bridge tests (segment_anything missing).",
    )

    return parser.parse_args()


def build_synthetic_correlation(device):
    """
    Return C_v&l of shape [2, 4, 21, 21].
    """

    corr = torch.full(
        (2, 4, GRID, GRID),
        0.20,
        device=device,
    )

    corr[0, 0][BLOB_A] = 0.30
    corr[0, 0][BLOB_B] = 0.30

    corr[0, 1, 0:2, :] = 0.30

    for y, x in TINY_CELLS:
        corr[0, 3, y, x] = 0.30

    return corr


def point_to_cell(points, image_size=IMAGE_SIZE, grid=GRID):
    """
    Invert PPG's cell -> pixel mapping. [..., 2] (x, y) -> (row, col).
    """

    stride = image_size / grid

    cells = torch.round(
        (points + 0.5) / stride - 0.5
    ).long()

    return cells[..., 1], cells[..., 0]


def check(condition, message):

    if not condition:
        raise AssertionError(message)

    print(f"  [ok] {message}")


# ---------------------------------------------------------------------
# PPG tests
# ---------------------------------------------------------------------

def test_ppg(device):

    print()
    print("-" * 70)
    print("PseudoPromptGenerator")
    print("-" * 70)

    corr = build_synthetic_correlation(device)

    ppg = PseudoPromptGenerator(
        num_objects=NUM_OBJECTS,
        alpha=0.5,
        temperature=0.01,
        softmax_dim="class",
        kmeans_iters=10,
        image_size=IMAGE_SIZE,
    )

    out = ppg(corr)

    B, N, K, H, W = 2, 4, NUM_OBJECTS, GRID, GRID

    # ------------------------------------------------------------
    # Shapes
    # ------------------------------------------------------------

    check(tuple(out["points"].shape) == (B, N, K, 2), "points shape")
    check(tuple(out["point_labels"].shape) == (B, N, K), "labels shape")
    check(tuple(out["masks"].shape) == (B, N, K, H, W), "masks shape")
    check(tuple(out["valid"].shape) == (B, N, K), "valid shape")
    check(tuple(out["cluster_ids"].shape) == (B, N, H, W), "cluster_ids shape")
    check(out["foreground"].dtype == torch.bool, "foreground is bool")

    for key in ("points", "masks", "probability"):
        check(torch.isfinite(out[key]).all().item(), f"{key} finite")

    labels = out["point_labels"]
    valid = out["valid"]
    points = out["points"]
    masks = out["masks"]

    check(
        set(labels.unique().tolist()) <= {-1, 1},
        "labels only take values {-1, 1}",
    )

    check(
        torch.equal(labels == 1, valid),
        "label 1 <=> valid region",
    )

    check(
        (points[valid] >= 0).all().item()
        and (points[valid] < IMAGE_SIZE).all().item(),
        "valid points lie inside the 336x336 image",
    )

    check(
        (points[~valid] == 0).all().item(),
        "invalid points are zeroed",
    )

    # ------------------------------------------------------------
    # Per-class behaviour
    # ------------------------------------------------------------

    check(
        not valid[0, 2].any().item()
        and masks[0, 2].abs().sum().item() == 0,
        "absent class -> no points, empty masks",
    )

    check(
        not valid[1].any().item(),
        "image with no signal -> no prompts for any class",
    )

    check(
        valid[0, 3].sum().item() == len(TINY_CELLS),
        f"tiny class ({len(TINY_CELLS)} cells) -> "
        f"{len(TINY_CELLS)} valid points",
    )

    check(
        valid[0, 1].sum().item() == K,
        "large class -> all N_o points valid",
    )

    rows, cols = point_to_cell(points[0, 0])

    in_a = (
        (rows >= 3) & (rows < 6) & (cols >= 3) & (cols < 6)
        & valid[0, 0]
    )
    in_b = (
        (rows >= 15) & (rows < 18) & (cols >= 15) & (cols < 18)
        & valid[0, 0]
    )

    check(
        in_a.any().item() and in_b.any().item(),
        "two separated blobs -> at least one point on each",
    )

    # ------------------------------------------------------------
    # Every valid point inside its own region
    # ------------------------------------------------------------

    rows, cols = point_to_cell(points)

    b_idx, n_idx, k_idx = torch.nonzero(valid, as_tuple=True)

    point_mask_values = masks[
        b_idx,
        n_idx,
        k_idx,
        rows[b_idx, n_idx, k_idx],
        cols[b_idx, n_idx, k_idx],
    ]

    check(
        (point_mask_values > 0).all().item(),
        "every valid point lies inside its own region mask",
    )

    # ------------------------------------------------------------
    # Regions: disjoint, union == foreground
    # ------------------------------------------------------------

    region_count = (masks > 0).sum(dim=2)

    check(
        (region_count <= 1).all().item(),
        "regions of a class are disjoint",
    )

    check(
        torch.equal(region_count.bool(), out["foreground"]),
        "union of regions == foreground",
    )

    check(
        (out["foreground"].sum(dim=1) <= 1).all().item(),
        "class softmax + alpha=0.5 -> no pixel claimed by two classes",
    )

    # ------------------------------------------------------------
    # Two objects, two clusters -> exactly one point per object
    # ------------------------------------------------------------

    out_two = PseudoPromptGenerator(
        num_objects=2,
        image_size=IMAGE_SIZE,
    )(corr)

    rows, cols = point_to_cell(out_two["points"][0, 0])

    hits_a = ((rows >= 3) & (rows < 6) & (cols >= 3) & (cols < 6)).sum()
    hits_b = ((rows >= 15) & (rows < 18) & (cols >= 15) & (cols < 18)).sum()

    check(
        out_two["valid"][0, 0].all().item()
        and hits_a.item() == 1
        and hits_b.item() == 1,
        "N_o=2 on two blobs -> exactly one point per blob",
    )

    # ------------------------------------------------------------
    # Determinism
    # ------------------------------------------------------------

    out_again = ppg(corr)

    check(
        all(
            torch.equal(out[key], out_again[key])
            for key in out
        ),
        "deterministic output",
    )

    # ------------------------------------------------------------
    # Spatial softmax mode
    # ------------------------------------------------------------

    ppg_spatial = PseudoPromptGenerator(
        num_objects=NUM_OBJECTS,
        alpha=1.0 / (GRID * GRID),
        temperature=0.01,
        softmax_dim="spatial",
        image_size=IMAGE_SIZE,
    )

    out_spatial = ppg_spatial(corr)

    prob_sum = out_spatial["probability"].flatten(2).sum(-1)

    check(
        torch.allclose(prob_sum, torch.ones_like(prob_sum), atol=1e-4),
        "spatial softmax sums to 1 over each class map",
    )

    check(
        out_spatial["valid"][0, 0].any().item(),
        "spatial softmax mode still finds the blobs",
    )

    return out


# ---------------------------------------------------------------------
# SAM bridge tests
# ---------------------------------------------------------------------

def test_sam_bridge(ppg_out, device, checkpoint):

    print()
    print("-" * 70)
    print("SAMPromptEncoderBridge")
    print("-" * 70)

    bridge = SAMPromptEncoderBridge(
        feature_size=GRID,
        image_size=IMAGE_SIZE,
        checkpoint=checkpoint,
    ).to(device)

    if checkpoint is not None:
        num_expected = len(bridge.prompt_encoder.state_dict())
        check(
            bridge.num_loaded_tensors == num_expected,
            f"loaded {bridge.num_loaded_tensors}/{num_expected} "
            f"prompt-encoder tensors from checkpoint (strict)",
        )
    else:
        print("  [--] no --sam-checkpoint given, using random init")

    check(
        bridge.mask_input_size == (4 * GRID, 4 * GRID),
        f"mask prompt size is 4x grid = {bridge.mask_input_size}",
    )

    out = bridge(
        ppg_out["points"],
        ppg_out["point_labels"],
        ppg_out["masks"],
    )

    B, N, K = ppg_out["point_labels"].shape
    C = 256

    check(
        tuple(out["sparse"].shape) == (B, N, K + 1, C),
        f"sparse prompts [B,Nc,K+1,C] = {tuple(out['sparse'].shape)}",
    )

    check(
        tuple(out["dense"].shape) == (B, N, C, GRID, GRID),
        f"dense prompts [B,Nc,C,H,W] = {tuple(out['dense'].shape)}",
    )

    check(
        tuple(out["dense_pe"].shape) == (1, C, GRID, GRID),
        "dense positional encoding [1,C,H,W]",
    )

    check(
        torch.isfinite(out["sparse"]).all().item()
        and torch.isfinite(out["dense"]).all().item(),
        "prompt embeddings finite",
    )

    check(
        torch.equal(
            out["has_prompt"],
            ppg_out["valid"].any(dim=-1),
        ),
        "has_prompt matches PPG validity",
    )

    pe = bridge.prompt_encoder

    not_a_point = pe.not_a_point_embed.weight[0]
    no_mask = pe.no_mask_embed.weight[0]

    # Absent class (batch 0, class 2): every sparse token is padding.
    check(
        torch.allclose(
            out["sparse"][0, 2],
            not_a_point.expand(K + 1, -1),
        ),
        "absent class -> all sparse tokens == not_a_point_embed",
    )

    check(
        torch.allclose(
            out["dense"][0, 2],
            no_mask.view(C, 1, 1).expand(C, GRID, GRID),
        ),
        "absent class -> dense prompt == no_mask_embed",
    )

    check(
        not torch.allclose(
            out["sparse"][0, 0, 0],
            not_a_point,
        ),
        "valid point token differs from padding token",
    )

    # Gradients reach the (trainable) prompt encoder.
    loss = out["sparse"].pow(2).mean() + out["dense"].pow(2).mean()
    loss.backward()

    check(
        pe.point_embeddings[1].weight.grad is not None
        and pe.mask_downscaling[0].weight.grad is not None,
        "gradients reach prompt-encoder parameters",
    )


def main():

    args = parse_args()

    print("=" * 70)
    print("ESC-Net PPG + SAM Prompt Encoder Unit Test")
    print("=" * 70)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print()
    print("Device:", device)

    ppg_out = test_ppg(device)

    if args.skip_sam:
        print()
        print("  [--] SAM bridge tests skipped")
    else:
        test_sam_bridge(
            ppg_out,
            device,
            args.sam_checkpoint,
        )

    print()
    print("=" * 70)
    print("PPG UNIT TEST: PASS")
    print("=" * 70)


if __name__ == "__main__":
    main()
