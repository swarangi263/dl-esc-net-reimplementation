"""
Unit test for the ESC-Net SAM block (paper Section 3.4, Eq. 2).

No dataset or CLIP model is needed. Runs on GPU if available,
otherwise on CPU. Needs segment_anything.

Inputs are built from the synthetic correlation map of
scripts/test_ppg.py (B=2, Nc=4, 21x21), passed through PPG and the
SAM prompt encoder, plus a random F_v.

Checks:
    - output shapes ([B,C,H,W] and per-class [B,Nc,256,H,W])
    - pretrained SAM two-way layers 0 and 1 load with strict=True
      and the weights really equal the checkpoint tensors
    - Eq. (2) fusion == shared 1x1 conv applied to every class map,
      then averaged (tied-weight concat conv)
    - output independent of class order
    - works for any number of classes (Nc = 1, 2, 4)
    - class chunking (1, 3, all) and gradient checkpointing do not
      change the output or the gradients
    - mismatched inputs are rejected with a ValueError
    - the prompts change the per-class refined features
    - gradients reach proj_in, the SAM two-way block and the fusion
    - ViT-L/14 sizes (C=768, 24x24 grid)
"""

import argparse

import torch

from models import (
    PseudoPromptGenerator,
    SAMPromptEncoderBridge,
    SAMBlock,
)
from models.sam_prompt import load_sam_checkpoint
from models.sam_block import SAM_LAYER_PREFIX

from scripts.test_ppg import (
    GRID,
    IMAGE_SIZE,
    build_synthetic_correlation,
    check,
)


VISION_DIM = 512


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--sam-checkpoint",
        type=str,
        default=None,
        help="Official SAM checkpoint. Without it the SAM block is "
             "randomly initialised (shape / logic tests only).",
    )

    return parser.parse_args()


def build_prompts(device, checkpoint):

    corr = build_synthetic_correlation(device)

    ppg_out = PseudoPromptGenerator(image_size=IMAGE_SIZE)(corr)

    bridge = SAMPromptEncoderBridge(
        feature_size=GRID,
        image_size=IMAGE_SIZE,
        checkpoint=checkpoint,
    ).to(device)

    with torch.no_grad():
        prompts = bridge(
            ppg_out["points"],
            ppg_out["point_labels"],
            ppg_out["masks"],
        )

    return prompts


def main():

    args = parse_args()

    print("=" * 70)
    print("ESC-Net SAM Block Unit Test")
    print("=" * 70)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print()
    print("Device:", device)

    torch.manual_seed(0)

    state = (
        load_sam_checkpoint(args.sam_checkpoint)
        if args.sam_checkpoint
        else None
    )

    prompts = build_prompts(device, state)

    sparse = prompts["sparse"]
    dense = prompts["dense"]
    dense_pe = prompts["dense_pe"]

    B, N = sparse.shape[:2]

    F_v = torch.randn(B, VISION_DIM, GRID, GRID, device=device)

    # ------------------------------------------------------------
    # Construction + weight loading
    # ------------------------------------------------------------

    print()
    print("-" * 70)
    print("Construction")
    print("-" * 70)

    blocks = [
        SAMBlock(
            vision_dim=VISION_DIM,
            sam_layer_index=index,
            checkpoint=state,
        ).to(device)
        for index in (0, 1)
    ]

    check(
        blocks[0].two_way.skip_first_layer_pe
        and not blocks[1].two_way.skip_first_layer_pe,
        "layer 0 skips first-layer PE, layer 1 does not (as in SAM)",
    )

    if state is not None:

        for index, block in enumerate(blocks):

            expected = len(block.two_way.state_dict())

            check(
                block.num_loaded_tensors == expected,
                f"SAM layer {index}: loaded "
                f"{block.num_loaded_tensors}/{expected} tensors (strict)",
            )

            key = SAM_LAYER_PREFIX.format(index) + "self_attn.q_proj.weight"

            check(
                torch.equal(
                    block.two_way.self_attn.q_proj.weight.cpu(),
                    state[key],
                ),
                f"SAM layer {index}: weights equal checkpoint tensors",
            )

    else:
        print("  [--] no --sam-checkpoint given, using random init")

    block = blocks[0]

    # ------------------------------------------------------------
    # Shapes
    # ------------------------------------------------------------

    print()
    print("-" * 70)
    print("Forward")
    print("-" * 70)

    refined, per_class = block(
        F_v, sparse, dense, dense_pe,
        return_per_class=True,
    )

    check(
        tuple(refined.shape) == (B, VISION_DIM, GRID, GRID),
        f"F'_v shape {tuple(refined.shape)}",
    )

    check(
        tuple(per_class.shape) == (B, N, 256, GRID, GRID),
        f"per-class (F^n_v)' shape {tuple(per_class.shape)}",
    )

    check(
        torch.isfinite(refined).all().item(),
        "F'_v finite",
    )

    # ------------------------------------------------------------
    # Eq. (2) tied-weight fusion
    # ------------------------------------------------------------

    per_class_fused = torch.stack(
        [block.fuse(per_class[:, n]) for n in range(N)],
        dim=1,
    ).mean(dim=1)

    check(
        torch.allclose(refined, per_class_fused, atol=1e-5),
        "Eq. (2): Conv(mean_n F^n) == mean_n Conv(F^n) (tied weights)",
    )

    # ------------------------------------------------------------
    # Class order, number of classes
    # ------------------------------------------------------------

    perm = torch.tensor([2, 0, 3, 1], device=device)

    refined_perm = block(
        F_v, sparse[:, perm], dense[:, perm], dense_pe,
    )

    check(
        torch.allclose(refined, refined_perm, atol=1e-5),
        "output independent of class order",
    )

    for num_classes in (1, 2, 4):

        out = block(
            F_v,
            sparse[:, :num_classes],
            dense[:, :num_classes],
            dense_pe,
        )

        check(
            tuple(out.shape) == (B, VISION_DIM, GRID, GRID),
            f"works with Nc = {num_classes}",
        )

    # ------------------------------------------------------------
    # Class chunking (memory option, must not change the output)
    # ------------------------------------------------------------

    default_chunk_size = block.class_chunk_size

    # 3 does not divide Nc = 4: chunks of 3 + 1 classes.
    for chunk_size in (1, 3, None):

        block.class_chunk_size = chunk_size

        refined_chunked, per_class_chunked = block(
            F_v, sparse, dense, dense_pe,
            return_per_class=True,
        )

        check(
            torch.allclose(refined, refined_chunked, atol=1e-5)
            and torch.allclose(per_class, per_class_chunked, atol=1e-5),
            f"class_chunk_size = {chunk_size}: same F'_v and per-class maps",
        )

    # Gradient checkpointing: same gradients as a plain backward pass.
    block.train()
    block.class_chunk_size = 3

    grads = []

    for use_checkpoint in (False, True):

        block.checkpoint_chunks = use_checkpoint
        block.zero_grad()

        block(F_v, sparse, dense, dense_pe).pow(2).mean().backward()

        grads.append(
            block.two_way.cross_attn_image_to_token.q_proj.weight.grad.clone()
        )

    check(
        torch.allclose(grads[0], grads[1], atol=1e-6),
        "checkpoint_chunks: same gradients as without checkpointing",
    )

    block.checkpoint_chunks = False
    block.class_chunk_size = default_chunk_size

    # ------------------------------------------------------------
    # Input checks
    # ------------------------------------------------------------

    bad_inputs = {
        "sparse prompts with wrong batch size":
            (F_v, sparse[:1], dense, dense_pe),
        "dense prompts with wrong class count":
            (F_v, sparse, dense[:, :2], dense_pe),
        "dense_pe on the wrong grid":
            (F_v, sparse, dense, dense_pe[..., :-1, :-1]),
        "integer F_v":
            (F_v.long(), sparse, dense, dense_pe),
    }

    for name, inputs in bad_inputs.items():

        try:
            block(*inputs)
            raised = False
        except ValueError:
            raised = True

        check(raised, f"rejects {name}")

    # ------------------------------------------------------------
    # Prompts matter
    # ------------------------------------------------------------

    # Class 0 (two blobs) vs class 2 (absent) of batch 0 got very
    # different prompts, so their refined maps must differ.
    check(
        not torch.allclose(per_class[0, 0], per_class[0, 2], atol=1e-4),
        "different prompts -> different per-class refined features",
    )

    # ------------------------------------------------------------
    # Gradients
    # ------------------------------------------------------------

    block.zero_grad()

    F_v_grad = F_v.clone().requires_grad_(True)

    block(F_v_grad, sparse, dense, dense_pe).pow(2).mean().backward()

    check(
        block.proj_in.weight.grad is not None
        and block.two_way.cross_attn_image_to_token.q_proj.weight.grad
        is not None
        and block.fuse.weight.grad is not None,
        "gradients reach proj_in, SAM two-way block and fusion conv",
    )

    check(
        F_v_grad.grad is not None
        and torch.isfinite(F_v_grad.grad).all().item(),
        "gradients flow back to F_v",
    )

    # ------------------------------------------------------------
    # ViT-L/14 sizes
    # ------------------------------------------------------------

    grid_l, dim_l = 24, 768

    block_l = SAMBlock(
        vision_dim=dim_l,
        sam_layer_index=1,
        checkpoint=state,
    ).to(device)

    out_l = block_l(
        torch.randn(1, dim_l, grid_l, grid_l, device=device),
        torch.randn(1, 3, 6, 256, device=device),
        torch.randn(1, 3, 256, grid_l, grid_l, device=device),
        torch.randn(1, 256, grid_l, grid_l, device=device),
    )

    check(
        tuple(out_l.shape) == (1, dim_l, grid_l, grid_l),
        f"ViT-L/14 sizes: F'_v {tuple(out_l.shape)}",
    )

    print()
    print("=" * 70)
    print("SAM BLOCK UNIT TEST: PASS")
    print("=" * 70)


if __name__ == "__main__":
    main()
