"""
ESC-Net CLIP Vision-Language Pipeline.

This module wraps the complete CLIP pipeline:

    image
      ->
    CLIP spatial visual feature F_v

    class names
      ->
    CLIP language feature F_l

    F_v + F_l
      ->
    cosine vision-language correlation C_v&l

Outputs:
    F_v   : [B, C, H, W]
    F_l   : [Nc, C]
    C_vl  : [B, Nc, H, W]

The resulting C_vl is the input expected by ESC-Net's
Pseudo Prompt Generator (PPG).
"""

from typing import Sequence

import torch
import torch.nn as nn

from models.clip_encoder import ESCNetCLIPEncoder
from models.correlation import VisionLanguageCorrelation


class ESCNetVisionLanguagePipeline(nn.Module):

    def __init__(
        self,
        model_name: str = "ViT-B/16",
        device: str = "cuda",
        fine_tune_attention: bool = False,
        fine_tune_policy: str = "all_attn",
    ):
        super().__init__()

        self.clip_encoder = ESCNetCLIPEncoder(
            model_name=model_name,
            device=device,
            fine_tune_attention=fine_tune_attention,
            fine_tune_policy=fine_tune_policy,
        )

        self.correlation = VisionLanguageCorrelation(
            normalize=True,
        )

    def forward(
        self,
        images: torch.Tensor,
        class_names: Sequence[str],
    ):
        """
        Parameters
        ----------
        images
            CLIP-normalized images.

            Shape:
                [B, 3, H, W]

        class_names
            Candidate semantic class names.

        Returns
        -------
        dict

            {
                "vision_features": F_v,
                "text_features": F_l,
                "correlation": C_vl,
            }
        """

        # ---------------------------------------------------------
        # CLIP spatial visual representation
        # ---------------------------------------------------------

        F_v = self.clip_encoder.encode_image_spatial(
            images,
            normalize=True,
        )

        # ---------------------------------------------------------
        # CLIP language representation
        # ---------------------------------------------------------

        F_l = self.clip_encoder.encode_text(
            class_names,
            normalize=True,
        )

        # ---------------------------------------------------------
        # ESC-Net Equation (1)
        # ---------------------------------------------------------

        C_vl = self.correlation(
            F_v,
            F_l,
        )

        return {
            "vision_features": F_v,
            "text_features": F_l,
            "correlation": C_vl,
        }

    def encode_image(
        self,
        images: torch.Tensor,
    ):
        """
        Convenience interface for F_v only.
        """

        return self.clip_encoder.encode_image_spatial(
            images,
            normalize=True,
        )

    def encode_text(
        self,
        class_names: Sequence[str],
    ):
        """
        Convenience interface for F_l only.
        """

        return self.clip_encoder.encode_text(
            class_names,
            normalize=True,
        )

    def get_trainable_clip_parameters(self):
        """
        Return trainable CLIP parameters.

        Useful when Member 4 creates the optimizer with a
        separate low-learning-rate CLIP parameter group.
        """

        return [
            parameter
            for parameter
            in self.clip_encoder.model.parameters()
            if parameter.requires_grad
        ]

    def get_trainable_clip_parameter_names(self):
        return (
            self.clip_encoder
            .get_trainable_parameter_names()
        )