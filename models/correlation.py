"""
Vision-Language Correlation for ESC-Net.

Paper:
    Section 3.2 - Vision-Language Correlation

Given:

    F_v : CLIP spatial visual features
          [B, C, H, W]

    F_l : CLIP language features
          [N_c, C]

ESC-Net computes cosine similarity between every spatial visual
feature and every candidate class text feature.

Output:

    C_vl : vision-language correlation map
           [B, N_c, H, W]

This corresponds to Equation (1) in the ESC-Net paper.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class VisionLanguageCorrelation(nn.Module):
    """
    ESC-Net vision-language correlation module.

    Parameters
    ----------
    normalize : bool
        If True, L2-normalize visual and language features before
        calculating their dot product.

        With normalized features:

            dot product == cosine similarity
    """

    def __init__(
        self,
        normalize: bool = True,
    ):
        super().__init__()

        self.normalize = normalize

    def forward(
        self,
        vision_features: torch.Tensor,
        text_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute ESC-Net vision-language correlation.

        Parameters
        ----------
        vision_features : torch.Tensor
            Spatial CLIP image features.

            Shape:
                [B, C, H, W]

        text_features : torch.Tensor
            CLIP language features.

            Shape:
                [N_c, C]

        Returns
        -------
        correlation : torch.Tensor
            Class-specific spatial correlation maps.

            Shape:
                [B, N_c, H, W]
        """

        # ---------------------------------------------------------
        # Shape validation
        # ---------------------------------------------------------

        if vision_features.ndim != 4:
            raise ValueError(
                "vision_features must have shape [B,C,H,W], "
                f"but got {tuple(vision_features.shape)}"
            )

        if text_features.ndim != 2:
            raise ValueError(
                "text_features must have shape [N_c,C], "
                f"but got {tuple(text_features.shape)}"
            )

        batch_size, vision_dim, height, width = (
            vision_features.shape
        )

        num_classes, text_dim = text_features.shape

        if vision_dim != text_dim:
            raise ValueError(
                "Visual and language embedding dimensions must match. "
                f"Visual C={vision_dim}, text C={text_dim}."
            )

        if num_classes == 0:
            raise ValueError(
                "text_features contains zero classes."
            )

        # ---------------------------------------------------------
        # Equation (1)
        #
        #             F_v(i) · F_l^n
        # C^n(i) = ---------------------
        #           ||F_v(i)|| ||F_l^n||
        #
        # ---------------------------------------------------------

        if self.normalize:

            # Visual feature vectors lie along channel dimension C.
            #
            # [B,C,H,W]
            vision_features = F.normalize(
                vision_features,
                p=2,
                dim=1,
            )

            # Text feature vectors lie along final dimension C.
            #
            # [N_c,C]
            text_features = F.normalize(
                text_features,
                p=2,
                dim=-1,
            )

        # ---------------------------------------------------------
        # Compute all class/spatial similarities simultaneously.
        #
        # b = batch
        # c = CLIP embedding dimension
        # h,w = spatial position
        # n = semantic class
        #
        # [B,C,H,W] x [N,C]
        #
        #       ->
        #
        # [B,N,H,W]
        # ---------------------------------------------------------

        correlation = torch.einsum(
            "bchw,nc->bnhw",
            vision_features,
            text_features,
        )

        return correlation