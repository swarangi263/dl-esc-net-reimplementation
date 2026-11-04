"""
CLIP encoder utilities for ESC-Net.

This module uses OpenAI's original CLIP implementation.

ESC-Net uses:
    - CLIP vision encoder
    - CLIP language encoder
    - image-text cosine correlation

This first implementation provides:
    1. CLIP model loading
    2. ESC-Net class-prompt construction
    3. CLIP text encoding
    4. CLIP attention-layer trainability configuration

Spatial image feature extraction will be added next.
"""

from typing import List, Sequence

import clip
import torch
import torch.nn as nn
import torch.nn.functional as F
import math



# ---------------------------------------------------------------------
# Prompt template
#
# Figure 2 of ESC-Net illustrates inputs such as:
#
#     "A photo of a {person}"
#     "A photo of a {bicycle}"
#     "A photo of a {road}"
#
# ---------------------------------------------------------------------

DEFAULT_PROMPT_TEMPLATE = "A photo of a {}"


class ESCNetCLIPEncoder(nn.Module):
    """
    OpenAI CLIP encoder wrapper for ESC-Net.

    Parameters
    ----------
    model_name : str
        OpenAI CLIP model name.

        Examples:
            "ViT-B/16"
            "ViT-L/14"

    device : str or torch.device
        Device on which the CLIP model is loaded.

    prompt_template : str
        Template used to convert semantic class names into text prompts.

    fine_tune_attention : bool
        If True:
            freeze all CLIP parameters first, then enable gradients
            for attention-related parameters.

        ESC-Net reports fine-tuning the attention layers of CLIP's
        image and text encoders.

    Notes
    -----
    This module currently implements the language branch only.

    Image spatial feature extraction will be added separately because
    ESC-Net requires spatial CLIP features rather than the standard
    global CLIP image embedding.
    """

    def __init__(
        self,
        model_name: str = "ViT-B/16",
        device: str = "cpu",
        prompt_template: str = DEFAULT_PROMPT_TEMPLATE,
        fine_tune_attention: bool = False,
        fine_tune_policy: str = "all_attn",
    ):
        super().__init__()

        self.model_name = model_name
        self.device_name = str(device)
        self.prompt_template = prompt_template

        # -------------------------------------------------------------
        # Load OpenAI CLIP
        # -------------------------------------------------------------

        self.model, self.preprocess = clip.load(
            model_name,
            device=device,
            jit=False,
        )

        # Store actual device from model parameters.
        self.device = next(
            self.model.parameters()
        ).device

        # -------------------------------------------------------------
        # Configure trainability
        # -------------------------------------------------------------

        if fine_tune_attention:
            self.enable_attention_finetuning(policy=fine_tune_policy)

    # -----------------------------------------------------------------
    # Prompt construction
    # -----------------------------------------------------------------

    def build_prompts(
        self,
        class_names: Sequence[str],
    ) -> List[str]:
        """
        Convert class names into ESC-Net/CLIP text prompts.

        Example
        -------
        ["person", "road"]

        becomes

        [
            "A photo of a person",
            "A photo of a road",
        ]
        """

        if len(class_names) == 0:
            raise ValueError(
                "class_names must contain at least one class."
            )

        prompts = [
            self.prompt_template.format(
                class_name
            )
            for class_name in class_names
        ]

        return prompts

    # -----------------------------------------------------------------
    # Text encoding
    # -----------------------------------------------------------------

    def encode_text(
        self,
        class_names: Sequence[str],
        normalize: bool = True,
    ) -> torch.Tensor:
        """
        Encode semantic class names using CLIP's language encoder.

        Parameters
        ----------
        class_names : sequence[str]
            Semantic class labels.

        normalize : bool
            L2-normalize embeddings for cosine similarity.

        Returns
        -------
        text_features : torch.Tensor
            Shape:

                [Nc, C]

            where:
                Nc = number of candidate classes
                C  = CLIP joint embedding dimension

        Paper notation stores Fl as [C, Nc].
        We use [Nc, C] because it is more convenient in PyTorch.
        """

        prompts = self.build_prompts(
            class_names
        )

        tokens = clip.tokenize(
            prompts,
            truncate=True,
        ).to(self.device)

        text_features = self.model.encode_text(
            tokens
        )

        # Keep numerical operations predictable downstream.
        text_features = text_features.float()

        if normalize:
            text_features = F.normalize(
                text_features,
                p=2,
                dim=-1,
            )

        return text_features
        # -----------------------------------------------------------------
    # Vision positional embedding
    # -----------------------------------------------------------------

    def _interpolate_visual_positional_embedding(
        self,
        grid_h: int,
        grid_w: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Resize OpenAI CLIP ViT positional embeddings to a new
        spatial patch grid.

        OpenAI ViT-B/16 is pretrained at 224x224:

            224 / 16 = 14

        therefore its positional embedding contains:

            1 CLS token + 14*14 patch positions

        ESC-Net uses 336x336 images:

            336 / 16 = 21

        therefore we need:

            1 CLS token + 21*21 patch positions

        The CLS positional embedding is kept unchanged.
        Spatial positional embeddings are bicubically interpolated.

        Returns
        -------
        positional_embedding : Tensor
            Shape:
                [1 + grid_h * grid_w, visual_width]
        """

        visual = self.model.visual

        pos_embed = visual.positional_embedding

        # -------------------------------------------------------------
        # Separate CLS and spatial positions
        # -------------------------------------------------------------

        cls_pos = pos_embed[:1]

        spatial_pos = pos_embed[1:]

        # Number of patches used by the pretrained checkpoint.
        num_pretrained_patches = spatial_pos.shape[0]

        pretrained_grid = int(
            math.sqrt(
                num_pretrained_patches
            )
        )

        if (
            pretrained_grid
            * pretrained_grid
            != num_pretrained_patches
        ):
            raise ValueError(
                "CLIP visual positional embeddings do not "
                "form a square spatial grid. "
                f"Found {num_pretrained_patches} patches."
            )

        # -------------------------------------------------------------
        # No interpolation needed
        # -------------------------------------------------------------

        if (
            pretrained_grid == grid_h
            and pretrained_grid == grid_w
        ):
            return pos_embed.to(
                device=device,
                dtype=dtype,
            )

        # -------------------------------------------------------------
        # [H*W, C]
        #       ->
        # [1, C, H, W]
        # -------------------------------------------------------------

        spatial_pos = spatial_pos.reshape(
            pretrained_grid,
            pretrained_grid,
            -1,
        )

        spatial_pos = spatial_pos.permute(
            2,
            0,
            1,
        ).unsqueeze(0)

        # Interpolation is numerically safer in float32.
        original_dtype = spatial_pos.dtype

        spatial_pos = F.interpolate(
            spatial_pos.float(),
            size=(
                grid_h,
                grid_w,
            ),
            mode="bicubic",
            align_corners=False,
        )

        # -------------------------------------------------------------
        # [1, C, H, W]
        #       ->
        # [H*W, C]
        # -------------------------------------------------------------

        spatial_pos = spatial_pos.squeeze(
            0
        ).permute(
            1,
            2,
            0,
        )

        spatial_pos = spatial_pos.reshape(
            grid_h * grid_w,
            -1,
        )

        spatial_pos = spatial_pos.to(
            dtype=original_dtype,
        )

        # -------------------------------------------------------------
        # Reattach CLS position
        # -------------------------------------------------------------

        pos_embed = torch.cat(
            [
                cls_pos,
                spatial_pos,
            ],
            dim=0,
        )

        return pos_embed.to(
            device=device,
            dtype=dtype,
        )


    # -----------------------------------------------------------------
    # Dense CLIP vision encoding
    # -----------------------------------------------------------------

    def encode_image_dense(
        self,
        images: torch.Tensor,
        normalize: bool = False,
    ) -> torch.Tensor:
        """
        Run the OpenAI CLIP ViT while retaining ALL ViT tokens.

        See _encode_image_tokens for details.

        Returns
        -------
        dense_features : Tensor
            [B, 1 + Hf*Wf, C]
        """

        dense_features, _ = self._encode_image_tokens(
            images,
            normalize=normalize,
            intermediate_layers=(),
        )

        return dense_features

    def _encode_image_tokens(
        self,
        images: torch.Tensor,
        normalize: bool = False,
        intermediate_layers: Sequence[int] = (),
    ):
        """
        Run the OpenAI CLIP ViT while retaining ALL ViT tokens.

        intermediate_layers : sequence[int]
            1-based indices of residual blocks whose output tokens are
            also returned (raw transformer width, before ln_post and
            the joint-space projection). Used as U-Net skip connections
            by the ESC-Net mask decoder (Section 3.6).

        This differs from:

            self.model.encode_image(images)

        which returns only the global CLS representation.

        Parameters
        ----------
        images : Tensor
            Shape:
                [B, 3, H, W]

            Images should already use OpenAI CLIP normalization.

        normalize : bool
            If True, L2 normalize each token embedding.

        Returns
        -------
        dense_features : Tensor
            Shape:
                [B, 1 + Hf*Wf, C]

            token 0:
                CLS token

            tokens 1...:
                spatial patch features

            C is CLIP's joint vision-language embedding dimension.

        intermediates : list[Tensor]
            One [B, 1 + Hf*Wf, width] tensor per requested layer,
            in the order given by intermediate_layers.
        """

        if images.ndim != 4:
            raise ValueError(
                "Expected images with shape [B,3,H,W], "
                f"got {tuple(images.shape)}"
            )

        if images.shape[1] != 3:
            raise ValueError(
                "Expected 3-channel RGB input, "
                f"got {images.shape[1]} channels."
            )

        visual = self.model.visual

        # -------------------------------------------------------------
        # Match CLIP weight precision.
        #
        # On CUDA, OpenAI CLIP frequently uses fp16 weights.
        # -------------------------------------------------------------

        x = images.to(
            dtype=visual.conv1.weight.dtype,
            device=self.device,
        )

        # -------------------------------------------------------------
        # Patch embedding
        #
        # ViT-B/16 @ 336:
        #
        # [B,3,336,336]
        #       ->
        # [B,768,21,21]
        # -------------------------------------------------------------

        x = visual.conv1(x)

        batch_size = x.shape[0]

        grid_h = x.shape[-2]
        grid_w = x.shape[-1]

        visual_width = x.shape[1]

        # -------------------------------------------------------------
        # Flatten spatial patches
        #
        # [B,C,H,W]
        #     ->
        # [B,H*W,C]
        # -------------------------------------------------------------

        x = x.reshape(
            batch_size,
            visual_width,
            grid_h * grid_w,
        )

        x = x.permute(
            0,
            2,
            1,
        )

        # -------------------------------------------------------------
        # Add CLS token
        # -------------------------------------------------------------

        cls_token = (
            visual.class_embedding
            .to(
                device=x.device,
                dtype=x.dtype,
            )
        )

        cls_token = cls_token + torch.zeros(
            batch_size,
            1,
            visual_width,
            dtype=x.dtype,
            device=x.device,
        )

        x = torch.cat(
            [
                cls_token,
                x,
            ],
            dim=1,
        )

        # -------------------------------------------------------------
        # Positional embedding
        #
        # This is where 14x14 -> 21x21 interpolation occurs for
        # ViT-B/16 at 336x336.
        # -------------------------------------------------------------

        positional_embedding = (
            self._interpolate_visual_positional_embedding(
                grid_h=grid_h,
                grid_w=grid_w,
                dtype=x.dtype,
                device=x.device,
            )
        )

        x = x + positional_embedding.unsqueeze(
            0
        )

        # -------------------------------------------------------------
        # Pre-transformer LayerNorm
        # -------------------------------------------------------------

        x = visual.ln_pre(x)

        # OpenAI CLIP transformer expects:
        #
        # [sequence, batch, channels]
        #
        # rather than:
        #
        # [batch, sequence, channels]
        # -------------------------------------------------------------

        x = x.permute(
            1,
            0,
            2,
        )

        # Run residual blocks one by one so intermediate outputs can be
        # captured. Equivalent to visual.transformer(x).
        resblocks = visual.transformer.resblocks

        for layer_idx in intermediate_layers:
            if not 1 <= layer_idx <= len(resblocks):
                raise ValueError(
                    f"intermediate layer {layer_idx} outside "
                    f"1..{len(resblocks)}"
                )

        captured = {}

        for layer_idx, block in enumerate(resblocks, start=1):

            x = block(x)

            if layer_idx in intermediate_layers:
                captured[layer_idx] = x.permute(1, 0, 2).float()

        intermediates = [
            captured[layer_idx]
            for layer_idx in intermediate_layers
        ]

        x = x.permute(
            1,
            0,
            2,
        )

        # -------------------------------------------------------------
        # OpenAI CLIP normally applies ln_post only to CLS.
        #
        # For dense vision-language matching we apply the same
        # normalization/projection to every token.
        # -------------------------------------------------------------

        x = visual.ln_post(x)

        # -------------------------------------------------------------
        # Project visual transformer width into CLIP's shared
        # vision-language embedding space.
        #
        # ViT-B/16:
        #
        # transformer width = 768
        # joint CLIP space   = 512
        #
        # After this operation visual and text features share
        # dimension C=512.
        # -------------------------------------------------------------

        if visual.proj is not None:
            x = x @ visual.proj

        x = x.float()

        if normalize:
            x = F.normalize(
                x,
                p=2,
                dim=-1,
            )

        return x, intermediates


    # -----------------------------------------------------------------
    # Spatial F_v + intermediate CLIP maps (mask decoder skips)
    # -----------------------------------------------------------------

    def encode_image_multilevel(
        self,
        images: torch.Tensor,
        intermediate_layers: Sequence[int],
        normalize: bool = True,
    ):
        """
        Produce F_v together with intermediate CLIP feature maps.

        Returns
        -------
        F_v : Tensor
            [B, C, Hf, Wf], same as encode_image_spatial.

        intermediate_maps : list[Tensor]
            One [B, width, Hf, Wf] map per requested layer.
            width = 768 for ViT-B/16, 1024 for ViT-L/14.
        """

        dense_features, intermediates = self._encode_image_tokens(
            images,
            normalize=normalize,
            intermediate_layers=tuple(intermediate_layers),
        )

        patch_size = self.model.visual.conv1.kernel_size[0]

        grid_h = images.shape[-2] // patch_size
        grid_w = images.shape[-1] // patch_size

        def to_map(tokens):
            # Drop CLS, [B, Hf*Wf, D] -> [B, D, Hf, Wf]
            return tokens[:, 1:, :].reshape(
                tokens.shape[0],
                grid_h,
                grid_w,
                -1,
            ).permute(0, 3, 1, 2).contiguous()

        F_v = to_map(dense_features)

        intermediate_maps = [
            to_map(tokens)
            for tokens in intermediates
        ]

        return F_v, intermediate_maps

    @property
    def num_vision_layers(self) -> int:
        return len(self.model.visual.transformer.resblocks)

    @property
    def vision_width(self) -> int:
        return self.model.visual.conv1.out_channels

    @property
    def embed_dim(self) -> int:
        return self.model.visual.output_dim


    # -----------------------------------------------------------------
    # Spatial ESC-Net vision feature F_v
    # -----------------------------------------------------------------

    def encode_image_spatial(
        self,
        images: torch.Tensor,
        normalize: bool = True,
    ) -> torch.Tensor:
        """
        Produce ESC-Net spatial CLIP feature F_v.

        Parameters
        ----------
        images : Tensor
            [B, 3, H, W]

        Returns
        -------
        F_v : Tensor
            [B, C, Hf, Wf]

        For ViT-B/16 at 336x336:

            Hf = 21
            Wf = 21
            C  = 512

        therefore:

            F_v = [B, 512, 21, 21]
        """

        dense_features = self.encode_image_dense(
            images,
            normalize=normalize,
        )

        # Remove CLS token.
        patch_features = dense_features[
            :,
            1:,
            :,
        ]

        batch_size = images.shape[0]

        patch_size = (
            self.model.visual.conv1.kernel_size[0]
        )

        grid_h = (
            images.shape[-2]
            // patch_size
        )

        grid_w = (
            images.shape[-1]
            // patch_size
        )

        expected_tokens = (
            grid_h * grid_w
        )

        if (
            patch_features.shape[1]
            != expected_tokens
        ):
            raise RuntimeError(
                "Unexpected number of CLIP patch tokens. "
                f"Expected {expected_tokens}, "
                f"got {patch_features.shape[1]}."
            )

        # -------------------------------------------------------------
        # [B, Hf*Wf, C]
        #
        #       ->
        #
        # [B, Hf, Wf, C]
        #
        #       ->
        #
        # [B, C, Hf, Wf]
        # -------------------------------------------------------------

        patch_features = patch_features.reshape(
            batch_size,
            grid_h,
            grid_w,
            -1,
        )

        F_v = patch_features.permute(
            0,
            3,
            1,
            2,
        ).contiguous()

        return F_v

    # -----------------------------------------------------------------
    # CLIP trainability
    # -----------------------------------------------------------------

    def freeze_all(self):
        """
        Freeze every CLIP parameter.
        """

        for parameter in self.model.parameters():
            parameter.requires_grad = False

    def enable_attention_finetuning(self,policy: str = "all_attn",):
        """
        Configure CLIP fine-tuning.

        Policies
        --------
        all_attn:
            Original ESC-Net reimplementation behaviour.
            Unfreezes all parameters belonging to CLIP attention modules.

        catseg_qv_pos:
            CAT-Seg-like behaviour adapted to OpenAI CLIP:
            - train Q and V portions of packed QKV attention parameters
            - freeze K portion
            - train visual/text positional embeddings
            - keep attention output projection frozen

        Notes
        -----
        OpenAI CLIP uses torch.nn.MultiheadAttention, where Q/K/V
        parameters are packed into attn.in_proj_weight and
        attn.in_proj_bias. Therefore CAT-Seg's separate q_proj/v_proj
        parameter policy must be emulated with gradient masks.
        """

        self.freeze_all()

        if policy == "all_attn":

            trainable_names = []

            for name, parameter in self.model.named_parameters():
                if ".attn." in name:
                    parameter.requires_grad = True
                    trainable_names.append(name)

            if len(trainable_names) == 0:
                raise RuntimeError(
                    "No CLIP attention parameters were found."
                )

            return

        if policy != "catseg_qv_pos":
            raise ValueError(
                f"Unknown CLIP fine-tuning policy: {policy}"
            )

        trainable_names = []

        # ---------------------------------------------------------
        # Positional embeddings
        # ---------------------------------------------------------

        for name, parameter in self.model.named_parameters():

            if "positional_embedding" in name:
                parameter.requires_grad = True
                trainable_names.append(name)

        # ---------------------------------------------------------
        # OpenAI CLIP MultiheadAttention:
        #
        # in_proj_weight =
        #     [ Q ]
        #     [ K ]
        #     [ V ]
        #
        # shape = [3 * D, D]
        #
        # We let the packed parameter participate in optimization,
        # but zero the K gradients.
        # ---------------------------------------------------------

        for module_name, module in self.model.named_modules():

            if not isinstance(module, nn.MultiheadAttention):
                continue

            # Packed Q/K/V weights
            if module.in_proj_weight is not None:

                module.in_proj_weight.requires_grad = True

                dim = module.embed_dim

                mask = torch.ones_like(
                    module.in_proj_weight
                )

                # Freeze K gradient (middle third).
                mask[dim:2 * dim] = 0

                module.in_proj_weight.register_hook(
                    lambda grad, mask=mask: grad * mask
                )

                trainable_names.append(
                    f"{module_name}.in_proj_weight [Q,V only]"
                )

            # Packed Q/K/V bias
            if module.in_proj_bias is not None:

                module.in_proj_bias.requires_grad = True

                dim = module.embed_dim

                bias_mask = torch.ones_like(
                    module.in_proj_bias
                )

                # Freeze K bias gradient.
                bias_mask[dim:2 * dim] = 0

                module.in_proj_bias.register_hook(
                    lambda grad, mask=bias_mask:
                        grad * mask
                )

                trainable_names.append(
                    f"{module_name}.in_proj_bias [Q,V only]"
                )

            # Important:
            # module.out_proj remains frozen.

        if len(trainable_names) == 0:
            raise RuntimeError(
                "No parameters were enabled for CAT-Seg-style "
                "CLIP fine-tuning."
            )
    # -----------------------------------------------------------------
    # Parameter reporting
    # -----------------------------------------------------------------

    def get_trainable_parameter_names(self):
        """
        Return names of all currently trainable CLIP parameters.
        """

        return [
            name
            for name, parameter
            in self.model.named_parameters()
            if parameter.requires_grad
        ]

    def count_parameters(self):
        """
        Return total/trainable parameter counts.
        """

        total = sum(
            parameter.numel()
            for parameter in self.model.parameters()
        )

        trainable = sum(
            parameter.numel()
            for parameter in self.model.parameters()
            if parameter.requires_grad
        )

        return {
            "total": total,
            "trainable": trainable,
        }