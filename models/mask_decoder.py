"""
Mask prediction decoder for ESC-Net.

Paper:
    Section 3.6 - Mask Prediction Decoder

"We use the simple upsampling layers of a U-Net architecture,
composed of bilinear interpolation and 3x3 convolution layers ...
and employ CLIP image encoder features as skip connections."

Input:
    C'_v&l from the last ESC block      [B, Nc, C, H, W]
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
"""

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_DECODER_DIMS = (128, 64, 32)
DEFAULT_SKIP_DIMS = (32, 16)

CHANNELS_PER_GROUP = 16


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
        C, channel width of C'_v&l.

    skip_in_dims : sequence[int]
        Channel width of each CLIP skip map, ordered coarse stage first
        (= deepest layer first). One per upsampling stage.

    decoder_dims : sequence[int]
        (stem, stage 1, ..., stage S) output widths.
        len(decoder_dims) == len(skip_in_dims) + 1.

    skip_dims : sequence[int]
        Width each skip is projected to before concatenation.
    """

    def __init__(
        self,
        in_dim: int,
        skip_in_dims: Sequence[int],
        decoder_dims: Sequence[int] = DEFAULT_DECODER_DIMS,
        skip_dims: Sequence[int] = DEFAULT_SKIP_DIMS,
    ):
        super().__init__()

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

        self.skip_projs = nn.ModuleList([
            nn.Conv2d(skip_in, skip_out, kernel_size=1)
            for skip_in, skip_out in zip(skip_in_dims, skip_dims)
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

        batch_size, num_classes, channels, height, width = (
            correlation_embedding.shape
        )

        x = self.stem(
            correlation_embedding.reshape(
                batch_size * num_classes, channels, height, width,
            )
        )

        for skip, skip_proj, stage in zip(
            skips,
            self.skip_projs,
            self.stages,
        ):

            x = F.interpolate(
                x,
                scale_factor=2,
                mode="bilinear",
                align_corners=False,
            )

            # Project once per image, then share across the Nc classes.
            s = F.interpolate(
                skip_proj(skip),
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
