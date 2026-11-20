"""
Mask prediction decoder for ESC-Net.

Paper:
    Section 3.6 - Mask Prediction Decoder

"We use the simple upsampling layers of a U-Net architecture,
composed of bilinear interpolation and 3x3 convolution layers ...
and employ CLIP image encoder features as skip connections."

Input:
    C'_v&l from the last ESC block      [B, Nc, W, H, W]
    intermediate CLIP feature maps      [B, width, H, W] each

Output:
    per-class mask logits               [B, Nc, 4H, 4W]
    (84 x 84 for ViT-B/16 @ 336; upsample to 336 for the loss /
    prediction)

Layout (default), every class decoded independently (batched):

    stem   : 3x3 conv          C    -> 128          @ H  x W
    stage 1: bilinear x2, concat skip(deep CLIP layer,    32 ch),
             3x3 conv          160  -> 64           @ 2H x 2W
    stage 2: bilinear x2, concat skip(shallow CLIP layer, 16 ch),
             3x3 conv          80   -> 32           @ 4H x 4W
    head   : 1x1 conv          32   -> 1            mask logit

Each 3x3 conv is followed by GroupNorm and ReLU.

Implementation choices not fixed by the paper (see 04_README_MASK.md):
number of upsampling stages (2), channel widths, which CLIP layers are
used as skips (1/3 and 2/3 of the depth: layers 4 and 8 of ViT-B/16,
8 and 16 of ViT-L/14), 1x1 conv projection of the skips, GroupNorm.
Classes are decoded in chunks (class_chunk_size), optionally with
gradient checkpointing, to bound memory for large Nc; the output is
unchanged (models/chunking.py).
"""

from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.chunking import run_class_chunks


DEFAULT_DECODER_DIMS = (128, 64, 32)
DEFAULT_SKIP_DIMS = (32, 16)

CHANNELS_PER_GROUP = 16

SKIP_UPSAMPLE_MODES = ("bilinear", "catseg")

# [CAT-Seg] width of the learned skip upsampling, one per stage
# (upsample1 / upsample2 in cat_seg_predictor / aggregator).
CATSEG_SKIP_UPSAMPLE_DIMS = (256, 128)


def default_skip_layers(num_layers: int):
    """
    CLIP layers used as skips: 2/3 and 1/3 of the depth, deepest first
    (the deeper layer feeds the coarser decoder stage, as in U-Net).

        ViT-B/16 (12 layers): (8, 4)
        ViT-L/14 (24 layers): (16, 8)
    """

    return (
        (2 * num_layers) // 3,
        num_layers // 3,
    )


def conv3x3_block(in_channels: int, out_channels: int) -> nn.Sequential:

    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
        ),
        nn.GroupNorm(
            max(1, out_channels // CHANNELS_PER_GROUP),
            out_channels,
        ),
        nn.ReLU(inplace=True),
    )


class MaskDecoder(nn.Module):
    """
    U-Net style upsampling decoder.

    Parameters
    ----------
    in_dim : int
        W, channel width of C'_v&l (the VLF width).

    skip_in_dims : sequence[int]
        Channel width of each CLIP skip map, ordered coarse stage first
        (= deepest layer first). One per upsampling stage.

    decoder_dims : sequence[int]
        (stem, stage 1, ..., stage S) output widths.
        len(decoder_dims) == len(skip_in_dims) + 1.

    skip_dims : sequence[int]
        Width each skip is projected to before concatenation.

    skip_upsample : str
        "bilinear": each skip is 1x1-projected at the CLIP grid and
        bilinearly resized to its stage (all runs up to O).
        "catseg": CAT-Seg's skip path. Skip i is upsampled by a learned
        ConvTranspose2d (x2, x4, ...) to its stage resolution, then
        projected by a 3x3 conv + ReLU. The decoder trunk (bilinear x2
        + 3x3 conv, paper Sec. 3.6) is the same in both modes.

    class_chunk_size : int, optional
        Classes per call (memory only, same output). None = all.

    checkpoint_chunks : bool
        Recompute each class chunk in the backward pass instead of
        storing its activations. Only active in training mode.
    """

    def __init__(
        self,
        in_dim: int,
        skip_in_dims: Sequence[int],
        decoder_dims: Sequence[int] = DEFAULT_DECODER_DIMS,
        skip_dims: Sequence[int] = DEFAULT_SKIP_DIMS,
        skip_upsample: str = "bilinear",
        class_chunk_size: Optional[int] = 16,
        checkpoint_chunks: bool = False,
    ):
        super().__init__()

        if skip_upsample not in SKIP_UPSAMPLE_MODES:
            raise ValueError(
                f"skip_upsample must be one of {SKIP_UPSAMPLE_MODES}, "
                f"got {skip_upsample!r}."
            )

        self.skip_upsample = skip_upsample
        self.class_chunk_size = class_chunk_size
        self.checkpoint_chunks = checkpoint_chunks

        if len(decoder_dims) != len(skip_in_dims) + 1:
            raise ValueError(
                "decoder_dims needs one entry for the stem plus one "
                "per skip stage."
            )

        if len(skip_dims) != len(skip_in_dims):
            raise ValueError(
                "skip_dims needs one entry per skip stage."
            )

        self.num_stages = len(skip_in_dims)

        self.stem = conv3x3_block(in_dim, decoder_dims[0])

        if skip_upsample == "bilinear":
            self.skip_projs = nn.ModuleList([
                nn.Conv2d(skip_in, skip_out, kernel_size=1)
                for skip_in, skip_out in zip(skip_in_dims, skip_dims)
            ])
        else:
            if self.num_stages > len(CATSEG_SKIP_UPSAMPLE_DIMS):
                raise ValueError(
                    f"skip_upsample='catseg' supports at most "
                    f"{len(CATSEG_SKIP_UPSAMPLE_DIMS)} skip stages."
                )

            # Stage i runs at 2^(i+1) x the CLIP grid.
            self.skip_projs = nn.ModuleList([
                nn.Sequential(
                    nn.ConvTranspose2d(
                        skip_in, up_dim,
                        kernel_size=2 ** (i + 1), stride=2 ** (i + 1),
                    ),
                    nn.Conv2d(up_dim, skip_out, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True),
                )
                for i, (skip_in, skip_out, up_dim) in enumerate(
                    zip(skip_in_dims, skip_dims, CATSEG_SKIP_UPSAMPLE_DIMS)
                )
            ])

        self.stages = nn.ModuleList([
            conv3x3_block(
                decoder_dims[i] + skip_dims[i],
                decoder_dims[i + 1],
            )
            for i in range(self.num_stages)
        ])

        self.head = nn.Conv2d(
            decoder_dims[-1],
            1,
            kernel_size=1,
        )

    def forward(
        self,
        correlation_embedding: torch.Tensor,
        skips: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        correlation_embedding : Tensor
            C'_v&l, [B, Nc, C, H, W].

        skips : sequence[Tensor]
            CLIP maps [B, width_i, H, W], coarse stage first.

        Returns
        -------
        logits : Tensor
            [B, Nc, H * 2^S, W * 2^S]
        """

        if len(skips) != self.num_stages:
            raise ValueError(
                f"Expected {self.num_stages} skip maps, got {len(skips)}."
            )

        # Project once per image, then share across all class chunks.
        projected = [
            skip_proj(skip)
            for skip, skip_proj in zip(skips, self.skip_projs)
        ]

        # Classes are decoded independently (GroupNorm is per sample),
        # so the chunked result equals the unchunked one.
        return run_class_chunks(
            self._decode,
            correlation_embedding,
            projected,
            chunk_size=self.class_chunk_size,
            use_checkpoint=self.checkpoint_chunks and self.training,
        )

    def _decode(
        self,
        correlation_embedding: torch.Tensor,
        projected_skips: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        """
        Decode one chunk of classes.

        correlation_embedding [B, n, C, H, W]
        projected_skips       [B, skip_dim_i, H, W] each

        returns               [B, n, H * 2^S, W * 2^S]
        """

        batch_size, num_classes, channels, height, width = (
            correlation_embedding.shape
        )

        x = self.stem(
            correlation_embedding.reshape(
                batch_size * num_classes, channels, height, width,
            )
        )

        for skip, stage in zip(projected_skips, self.stages):

            x = F.interpolate(
                x,
                scale_factor=2,
                mode="bilinear",
                align_corners=False,
            )

            # "catseg" skips are already at the stage resolution.
            s = skip if skip.shape[-2:] == x.shape[-2:] else F.interpolate(
                skip,
                size=x.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

            s = s.unsqueeze(1).expand(
                -1, num_classes, -1, -1, -1,
            ).reshape(
                batch_size * num_classes, -1, *x.shape[-2:],
            )

            x = stage(torch.cat([x, s], dim=1))

        logits = self.head(x)

        return logits.view(
            batch_size,
            num_classes,
            *logits.shape[-2:],
        )
