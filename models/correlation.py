"""
Vision-language correlation (paper Sec. 3.2, Eq. 1): cosine similarity
between every image position of F_v [B, C, H, W] and every class text
feature F_l [Nc, C], giving C_v&l [B, Nc, H, W].
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class VisionLanguageCorrelation(nn.Module):
    """normalize: L2-normalise both sides, so the dot product is cosine."""

    def __init__(self, normalize: bool = True):
        super().__init__()

        self.normalize = normalize

    def forward(
        self, vision_features: torch.Tensor, text_features: torch.Tensor
    ) -> torch.Tensor:
        """F_v [B, C, H, W], F_l [Nc, C] -> C_v&l [B, Nc, H, W]."""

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

        batch_size, vision_dim, height, width = vision_features.shape

        num_classes, text_dim = text_features.shape

        if vision_dim != text_dim:
            raise ValueError(
                "Visual and language embedding dimensions must match. "
                f"Visual C={vision_dim}, text C={text_dim}."
            )

        if num_classes == 0:
            raise ValueError("text_features contains zero classes.")

        # Eq. (1): C^n(i) = F_v(i) . F_l^n / (||F_v(i)|| ||F_l^n||)
        if self.normalize:

            vision_features = F.normalize(vision_features, p=2, dim=1)

            text_features = F.normalize(text_features, p=2, dim=-1)

        correlation = torch.einsum(
            "bchw,nc->bnhw", vision_features, text_features
        )

        return correlation
