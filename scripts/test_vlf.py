"""
Unit test for the ESC-Net Vision-Language Fusion module
(paper Section 3.5, Figure 4).

Synthetic tensors only: no dataset, CLIP or SAM needed.
Runs on GPU if available, otherwise on CPU.

Checks:
    - window partition / reverse round trip
    - Swin shift mask blocks cross-region attention, padding mask
      blocks padded keys
    - output shapes for ViT-B/16 (C=512, 21x21) and ViT-L/14
      (C=768, 24x24, padded windows)
    - padding does not leak: the vision block output on the valid
      grid is unchanged by what is in the padded area
    - linear attention equals the explicit Katharopoulos formula
    - order-agnostic: permuting the classes (correlation + text)
      permutes the output the same way
    - any number of classes (Nc = 1, 7, 171)
    - class chunking and gradient checkpointing do not change the
      output or the gradients
    - shifted and non-shifted blocks differ
    - gradients reach every sub-module
"""

import torch
import torch.nn.functional as F

from models import VisionLanguageFusion
from models.vlf import (
    LinearCrossAttention,
    VisionAttentionBlock,
    build_window_mask,
    window_partition,
    window_reverse,
    MASK_VALUE,
)

from scripts.test_ppg import check


def test_windows(device):

    print()
    print("-" * 70)
    print("Window helpers")
    print("-" * 70)

    x = torch.randn(2, 21, 28, 5, device=device)

    windows = window_partition(x, 7)

    check(
        tuple(windows.shape) == (2, 12, 49, 5),
        "partition 21x28 into 3x4 windows of 49 tokens",
    )

    check(
        torch.equal(window_reverse(windows, 7, 21, 28), x),
        "reverse(partition(x)) == x",
    )

    # Shifted windows on an unpadded 21x21 grid.
    mask = build_window_mask(21, 21, 21, 21, 7, 3, device)

    check(
        tuple(mask.shape) == (9, 49, 49),
        "shift mask shape [nW, N, N]",
    )

    check(
        set(mask.unique().tolist()) <= {0.0, MASK_VALUE, 2 * MASK_VALUE},
        "mask values are 0 / masked",
    )

    check(
        (mask[0] == 0).all().item(),
        "top-left window (no wrap-around) is fully unmasked",
    )

    check(
        (mask[-1] != 0).any().item(),
        "bottom-right window (wrap-around) has masked pairs",
    )

    check(
        (torch.diagonal(mask, dim1=-2, dim2=-1) == 0).all().item(),
        "every token may attend to itself",
    )

    # Padding only: 24x24 grid in 28x28 windows.
    pad_mask = build_window_mask(24, 24, 28, 28, 7, 0, device)

    # Last window covers rows/cols 21..27 -> 3x3 valid, rest padded.
    valid_keys = (pad_mask[-1, 0] == 0).sum().item()

    check(
        valid_keys == 9,
        f"padded window: only the 9 real keys are attendable "
        f"(got {valid_keys})",
    )


def test_padding_does_not_leak(device):

    print()
    print("-" * 70)
    print("Padding")
    print("-" * 70)

    block = VisionAttentionBlock(
        in_dim=32,
        dim=32,
        num_heads=4,
        window_size=7,
        shift=True,
    ).to(device).eval()

    with torch.no_grad():
        out = block(torch.randn(1, 24, 24, 32, device=device))

    check(
        tuple(out.shape) == (1, 24, 24, 32),
        "24x24 input (padded to 28x28) -> 24x24 output",
    )

    check(
        torch.isfinite(out).all().item(),
        "padded / shifted window attention is finite",
    )

    # One 7x7 window where only the top-left 3x3 cells are real.
    # Changing the padded tokens must not change the real tokens'
    # outputs, i.e. padded keys are masked out.
    attn = block.attn

    mask = build_window_mask(3, 3, 7, 7, 7, 0, device)

    real = torch.tensor(
        [r * 7 + c for r in range(3) for c in range(3)],
        device=device,
    )

    padded = torch.ones(49, dtype=torch.bool, device=device)
    padded[real] = False

    windows = torch.randn(1, 1, 49, 32, device=device)

    garbage = windows.clone()
    garbage[:, :, padded] = 100.0 * torch.randn_like(
        garbage[:, :, padded]
    )

    with torch.no_grad():
        out_a = attn(windows, mask)[:, :, real]
        out_b = attn(garbage, mask)[:, :, real]

    check(
        torch.allclose(out_a, out_b, atol=1e-5),
        "padded keys are masked: real tokens ignore padded content",
    )


def test_linear_attention(device):

    print()
    print("-" * 70)
    print("Linear attention")
    print("-" * 70)

    attn = LinearCrossAttention(dim=16, text_dim=16, num_heads=2).to(device)

    queries = torch.randn(3, 5, 16, device=device)
    text = torch.randn(5, 16, device=device)

    with torch.no_grad():

        out = attn(queries, text)

        # Explicit formula, head by head.
        q = (F.elu(attn.q_proj(queries)) + 1).view(3, 5, 2, 8)
        k = (F.elu(attn.k_proj(text)) + 1).view(5, 2, 8)
        v = attn.v_proj(text).view(5, 2, 8)

        sim = torch.einsum("bnhd,mhd->bnhm", q, k)

        ref = torch.einsum("bnhm,mhd->bnhd", sim, v) / (
            sim.sum(-1, keepdim=True) + attn.eps
        )

        ref = attn.out_proj(ref.reshape(3, 5, 16))

    check(
        torch.allclose(out, ref, atol=1e-5),
        "matches phi(q)^T sum phi(k) v^T / phi(q)^T sum phi(k)",
    )


def test_vlf(device, dim, grid, num_classes, shift):

    torch.manual_seed(0)

    vlf = VisionLanguageFusion(
        dim=dim,
        shift=shift,
    ).to(device)

    corr = torch.rand(1, num_classes, grid, grid, device=device) * 0.4
    vision = torch.randn(1, dim, grid, grid, device=device)
    text = F.normalize(torch.randn(num_classes, dim, device=device), dim=-1)

    out = vlf(corr, vision, text)

    return vlf, corr, vision, text, out


def main():

    print("=" * 70)
    print("ESC-Net VLF Unit Test")
    print("=" * 70)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print()
    print("Device:", device)

    test_windows(device)
    test_padding_does_not_leak(device)
    test_linear_attention(device)

    print()
    print("-" * 70)
    print("VisionLanguageFusion")
    print("-" * 70)

    # ------------------------------------------------------------
    # Shapes
    # ------------------------------------------------------------

    vlf, corr, vision, text, out = test_vlf(device, 512, 21, 7, False)

    check(
        tuple(out.shape) == (1, 7, 512, 21, 21),
        f"ViT-B/16: C'_v&l {tuple(out.shape)}",
    )

    check(
        vlf.vision_block.attn.num_heads == 8,
        "C=512 -> 8 heads (head dim 64)",
    )

    check(torch.isfinite(out).all().item(), "output finite")

    _, _, _, _, out_l = test_vlf(device, 768, 24, 3, True)

    check(
        tuple(out_l.shape) == (1, 3, 768, 24, 24),
        f"ViT-L/14 (padded windows): C'_v&l {tuple(out_l.shape)}",
    )

    # ------------------------------------------------------------
    # Order-agnostic
    # ------------------------------------------------------------

    perm = torch.tensor([3, 0, 6, 1, 5, 2, 4], device=device)

    with torch.no_grad():
        out_perm = vlf(corr[:, perm], vision, text[perm])

    check(
        torch.allclose(out_perm, out[:, perm], atol=1e-4),
        "permuting classes permutes the output (order-agnostic)",
    )

    # ------------------------------------------------------------
    # Any number of classes
    # ------------------------------------------------------------

    for num_classes in (1, 7, 171):

        with torch.no_grad():
            out_n = vlf(
                torch.rand(1, num_classes, 21, 21, device=device),
                vision,
                F.normalize(
                    torch.randn(num_classes, 512, device=device),
                    dim=-1,
                ),
            )

        check(
            tuple(out_n.shape) == (1, num_classes, 512, 21, 21),
            f"works with Nc = {num_classes}",
        )

    # ------------------------------------------------------------
    # Class chunking / checkpointing (memory only, same result)
    # ------------------------------------------------------------

    # 3 does not divide Nc = 7: chunks of 3 + 3 + 1 classes.
    vlf.class_chunk_size = 3

    with torch.no_grad():
        out_chunked = vlf(corr, vision, text)

    check(
        torch.allclose(out_chunked, out, atol=1e-5),
        "class_chunk_size = 3: same C'_v&l (full F_l in every chunk)",
    )

    grads = []

    for use_checkpoint in (False, True):

        vlf.checkpoint_chunks = use_checkpoint
        vlf.zero_grad()

        vlf(corr, vision, text).pow(2).mean().backward()

        grads.append(vlf.language_block.attn.k_proj.weight.grad.clone())

    check(
        torch.allclose(grads[0], grads[1], atol=1e-6),
        "checkpoint_chunks: same gradients as without checkpointing",
    )

    vlf.class_chunk_size = 16
    vlf.checkpoint_chunks = False

    # ------------------------------------------------------------
    # Shift changes the result
    # ------------------------------------------------------------

    vlf_shift = VisionLanguageFusion(dim=512, shift=True).to(device)
    vlf_shift.load_state_dict(vlf.state_dict())

    with torch.no_grad():
        out_shift = vlf_shift(corr, vision, text)

    check(
        not torch.allclose(out_shift, out, atol=1e-4),
        "shifted-window block differs from regular-window block",
    )

    # ------------------------------------------------------------
    # Gradients
    # ------------------------------------------------------------

    vlf.zero_grad()

    vlf(corr, vision, text).pow(2).mean().backward()

    named = {
        "corr_embed": vlf.corr_embed.weight,
        "vision input_proj": vlf.vision_block.input_proj.weight,
        "window qkv": vlf.vision_block.attn.qkv.weight,
        "relative position bias":
            vlf.vision_block.attn.relative_position_bias_table,
        "language q_proj": vlf.language_block.attn.q_proj.weight,
        "language k_proj (text)": vlf.language_block.attn.k_proj.weight,
        "language FFN": vlf.language_block.ffn.net[0].weight,
    }

    for name, param in named.items():
        check(
            param.grad is not None
            and torch.isfinite(param.grad).all().item(),
            f"gradient reaches {name}",
        )

    print()
    print("=" * 70)
    print("VLF UNIT TEST: PASS")
    print("=" * 70)


if __name__ == "__main__":
    main()
