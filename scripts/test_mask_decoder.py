"""
Unit test for the ESC-Net mask prediction decoder
(paper Section 3.6).

Synthetic tensors only: no dataset, CLIP or SAM needed.
Runs on GPU if available, otherwise on CPU.

Checks:
    - default CLIP skip layers: (8, 4) for 12 layers, (16, 8) for 24
    - output shapes: 21x21 -> 84x84 (ViT-B/16), 24x24 -> 96x96
      (ViT-L/14), and bilinear upsampling to 336x336
    - classes are decoded independently: changing one class's input
      changes only that class's logits
    - permuting classes permutes the logits
    - class chunking and gradient checkpointing do not change the
      logits or the gradients
    - the CLIP skip connections are actually used
    - gradients reach stem, skip projections, stages and head
"""

import torch
import torch.nn.functional as F

from models import MaskDecoder
from models.mask_decoder import default_skip_layers

from scripts.test_ppg import check


def build(device, dim, width, grid, num_classes, batch_size=2):

    torch.manual_seed(0)

    decoder = MaskDecoder(
        in_dim=dim,
        skip_in_dims=[width, width],
    ).to(device)

    embedding = torch.randn(
        batch_size, num_classes, dim, grid, grid, device=device,
    )

    skips = [
        torch.randn(batch_size, width, grid, grid, device=device)
        for _ in range(2)
    ]

    return decoder, embedding, skips


def main():

    print("=" * 70)
    print("ESC-Net Mask Decoder Unit Test")
    print("=" * 70)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print()
    print("Device:", device)
    print()

    check(default_skip_layers(12) == (8, 4), "ViT-B/16 skips: layers (8, 4)")
    check(default_skip_layers(24) == (16, 8), "ViT-L/14 skips: layers (16, 8)")

    # ------------------------------------------------------------
    # Shapes
    # ------------------------------------------------------------

    decoder, embedding, skips = build(device, 512, 768, 21, 5)

    logits = decoder(embedding, skips)

    check(
        tuple(logits.shape) == (2, 5, 84, 84),
        f"ViT-B/16: logits {tuple(logits.shape)} (4x upsampling)",
    )

    check(torch.isfinite(logits).all().item(), "logits finite")

    full = F.interpolate(
        logits, size=(336, 336), mode="bilinear", align_corners=False,
    )

    check(
        tuple(full.shape) == (2, 5, 336, 336),
        "bilinear to input resolution: 336x336",
    )

    decoder_l, embedding_l, skips_l = build(device, 768, 1024, 24, 2, 1)

    check(
        tuple(decoder_l(embedding_l, skips_l).shape) == (1, 2, 96, 96),
        "ViT-L/14: logits (1, 2, 96, 96)",
    )

    # ------------------------------------------------------------
    # Class independence / order
    # ------------------------------------------------------------

    with torch.no_grad():

        changed = embedding.clone()
        changed[:, 0] = torch.randn_like(changed[:, 0])

        logits_changed = decoder(changed, skips)

    check(
        not torch.allclose(logits_changed[:, 0], logits[:, 0])
        and torch.allclose(logits_changed[:, 1:], logits[:, 1:], atol=1e-5),
        "changing class 0 changes only class 0's logits",
    )

    perm = torch.tensor([4, 2, 0, 3, 1], device=device)

    with torch.no_grad():
        logits_perm = decoder(embedding[:, perm], skips)

    check(
        torch.allclose(logits_perm, logits[:, perm], atol=1e-5),
        "permuting classes permutes the logits",
    )

    # ------------------------------------------------------------
    # Class chunking / checkpointing (memory only, same result)
    # ------------------------------------------------------------

    # 2 does not divide Nc = 5: chunks of 2 + 2 + 1 classes.
    decoder.class_chunk_size = 2

    with torch.no_grad():
        logits_chunked = decoder(embedding, skips)

    check(
        torch.allclose(logits_chunked, logits, atol=1e-5),
        "class_chunk_size = 2: same logits",
    )

    grads = []

    for use_checkpoint in (False, True):

        decoder.checkpoint_chunks = use_checkpoint
        decoder.zero_grad()

        decoder(embedding, skips).pow(2).mean().backward()

        grads.append(decoder.skip_projs[0].weight.grad.clone())

    check(
        torch.allclose(grads[0], grads[1], atol=1e-6),
        "checkpoint_chunks: same gradients as without checkpointing",
    )

    decoder.class_chunk_size = 16
    decoder.checkpoint_chunks = False

    # ------------------------------------------------------------
    # Skips are used
    # ------------------------------------------------------------

    for index in range(2):

        other = [s.clone() for s in skips]
        other[index] = torch.randn_like(other[index])

        with torch.no_grad():
            logits_other = decoder(embedding, other)

        check(
            not torch.allclose(logits_other, logits, atol=1e-4),
            f"skip {index} (CLIP layer {default_skip_layers(12)[index]}) "
            f"affects the output",
        )

    # ------------------------------------------------------------
    # Gradients
    # ------------------------------------------------------------

    decoder.zero_grad()

    decoder(embedding, skips).pow(2).mean().backward()

    named = {
        "stem": decoder.stem[0].weight,
        "skip projection 0": decoder.skip_projs[0].weight,
        "skip projection 1": decoder.skip_projs[1].weight,
        "stage 1": decoder.stages[0][0].weight,
        "stage 2": decoder.stages[1][0].weight,
        "head": decoder.head.weight,
    }

    for name, param in named.items():
        check(
            param.grad is not None
            and torch.isfinite(param.grad).all().item(),
            f"gradient reaches {name}",
        )

    print()
    print("=" * 70)
    print("MASK DECODER UNIT TEST: PASS")
    print("=" * 70)


if __name__ == "__main__":
    main()
