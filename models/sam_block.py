"""
SAM block for ESC-Net.

Paper:
    Section 3.4 - SAM Block, Equation (2)

ESC-Net re-uses the transformer decoder block of SAM's mask decoder
(a "two-way attention block") to aggregate the spatial context of the
CLIP image features, guided by the pseudo prompts from PPG.

For every class n (all classes batched in parallel):

    (F^n_v)' = BCA( SA(P^n), F_v )

        SA   : prompt self-attention
        BCA  : bidirectional cross-attention
               token -> image, then image -> token

and the Nc refined maps are fused by a 1x1 convolution:

    F'_v = Conv( [F^1_v ; F^2_v ; ... ; F^Nc_v] )

Pretrained SAM pieces used (segment_anything, sam_vit_b_01ec64.pth):

    mask_decoder.transformer.layers.{0,1}   TwoWayAttentionBlock
        embedding_dim  = 256
        num_heads      = 8
        mlp_dim        = 2048
        activation     = ReLU
        attention_downsample_rate = 2
        layer 0: skip_first_layer_pe = True

Implementation choices not fixed by the paper (see README_SAM.md):

    - CLIP F_v has C = 512 / 768 channels, SAM works in 256, so a 1x1
      conv projects C -> 256 before the block. The Eq. (2) 1x1 conv
      maps 256 -> C after it.

    - Eq. (2) concatenates Nc maps, but Nc changes between datasets
      (171 train, 150 / 847 / 59 / 459 / 20 test). A 1x1 conv on the
      concatenation can only work for every Nc if its weights are tied
      across the Nc slots; a tied linear map over a concatenation is
      the same as applying it to the class sum. We use the class mean
      (sum / Nc) so the feature scale does not change with Nc:
      Conv(mean_n F^n_v), order-agnostic and valid for any Nc.

    - SAM's pretrained mask decoder has only 2 two-way blocks but the
      paper uses N = 4 ESC blocks. ESC block i is initialized from
      SAM layer (i mod 2): layers 0, 1, 0, 1. Each ESC block owns an
      independent copy that is fine-tuned separately.
"""

from typing import Optional

import torch
import torch.nn as nn

from models.sam_prompt import (
    SAMCheckpoint,
    SAM_PROMPT_EMBED_DIM,
    load_sam_submodule_weights,
)


SAM_NUM_HEADS = 8
SAM_MLP_DIM = 2048
SAM_ATTENTION_DOWNSAMPLE_RATE = 2
SAM_NUM_PRETRAINED_LAYERS = 2

SAM_LAYER_PREFIX = "mask_decoder.transformer.layers.{}."


class SAMBlock(nn.Module):
    """
    One ESC-Net SAM block.

    Parameters
    ----------
    vision_dim : int
        Channel width C of CLIP F_v (512 for ViT-B/16, 768 for L/14).

    sam_layer_index : int
        Which pretrained SAM two-way layer (0 or 1) initializes this
        block. Layer 0 uses skip_first_layer_pe=True, as in SAM.

    checkpoint : str or state dict, optional
        Official SAM checkpoint. None keeps random initialization,
        which is the "rand init" ablation of Table 2 (b).
    """

    def __init__(
        self,
        vision_dim: int,
        sam_layer_index: int = 0,
        checkpoint: Optional[SAMCheckpoint] = None,
        embed_dim: int = SAM_PROMPT_EMBED_DIM,
        num_heads: int = SAM_NUM_HEADS,
        mlp_dim: int = SAM_MLP_DIM,
        attention_downsample_rate: int = SAM_ATTENTION_DOWNSAMPLE_RATE,
    ):
        super().__init__()

        from segment_anything.modeling.transformer import (
            TwoWayAttentionBlock,
        )

        if not 0 <= sam_layer_index < SAM_NUM_PRETRAINED_LAYERS:
            raise ValueError(
                f"sam_layer_index must be in "
                f"[0, {SAM_NUM_PRETRAINED_LAYERS}), got {sam_layer_index}"
            )

        self.vision_dim = vision_dim
        self.embed_dim = embed_dim
        self.sam_layer_index = sam_layer_index

        # -------------------------------------------------------------
        # CLIP width -> SAM width
        # -------------------------------------------------------------

        self.proj_in = nn.Conv2d(
            vision_dim,
            embed_dim,
            kernel_size=1,
        )

        # -------------------------------------------------------------
        # Pretrained SAM two-way attention block: SA + BCA
        # -------------------------------------------------------------

        self.two_way = TwoWayAttentionBlock(
            embedding_dim=embed_dim,
            num_heads=num_heads,
            mlp_dim=mlp_dim,
            activation=nn.ReLU,
            attention_downsample_rate=attention_downsample_rate,
            skip_first_layer_pe=(sam_layer_index == 0),
        )

        self.num_loaded_tensors = 0

        if checkpoint is not None:
            self.num_loaded_tensors = load_sam_submodule_weights(
                self.two_way,
                checkpoint,
                SAM_LAYER_PREFIX.format(sam_layer_index),
            )

        # -------------------------------------------------------------
        # Eq. (2) 1x1 conv, weights tied across the Nc class slots
        # -------------------------------------------------------------

        self.fuse = nn.Conv2d(
            embed_dim,
            vision_dim,
            kernel_size=1,
        )

    def forward(
        self,
        vision_features: torch.Tensor,
        sparse_prompts: torch.Tensor,
        dense_prompts: torch.Tensor,
        dense_pe: torch.Tensor,
        return_per_class: bool = False,
    ):
        """
        Parameters
        ----------
        vision_features : Tensor
            F_v, [B, C, H, W].

        sparse_prompts : Tensor
            P_sparse, [B, Nc, T, 256] (T = N_o + 1).

        dense_prompts : Tensor
            P_dense, [B, Nc, 256, H, W].

        dense_pe : Tensor
            [1, 256, H, W] positional encoding of the image grid.

        return_per_class : bool
            Also return the per-class refined maps (F^n_v)'.

        Returns
        -------
        refined : Tensor
            F'_v, [B, C, H, W].

        per_class : Tensor, only if return_per_class
            [B, Nc, 256, H, W].
        """

        batch_size, channels, height, width = vision_features.shape
        num_classes, num_tokens = sparse_prompts.shape[1:3]

        if channels != self.vision_dim:
            raise ValueError(
                f"Expected F_v with {self.vision_dim} channels, "
                f"got {channels}."
            )

        if dense_prompts.shape[-2:] != (height, width):
            raise ValueError(
                f"Dense prompts {tuple(dense_prompts.shape[-2:])} do not "
                f"match F_v grid {(height, width)}."
            )

        embed_dim = self.embed_dim
        num_pixels = height * width

        # -------------------------------------------------------------
        # SAM: image embedding + dense prompt, one copy per class
        #
        # [B, C, H, W] -> [B, 256, H, W] -> [B, Nc, 256, H, W]
        # -------------------------------------------------------------

        image = self.proj_in(vision_features)

        image = image.unsqueeze(1) + dense_prompts

        # [B*Nc, H*W, 256]
        keys = image.flatten(3).transpose(2, 3).reshape(
            batch_size * num_classes,
            num_pixels,
            embed_dim,
        )

        # [1, H*W, 256], broadcast over B*Nc
        key_pe = dense_pe.flatten(2).transpose(1, 2)

        # [B*Nc, T, 256]
        queries = sparse_prompts.reshape(
            batch_size * num_classes,
            num_tokens,
            embed_dim,
        )

        # -------------------------------------------------------------
        # SA(P^n) followed by BCA(., F_v). As in SAM, the original
        # prompt embeddings are the query positional encoding.
        # -------------------------------------------------------------

        _, keys = self.two_way(
            queries=queries,
            keys=keys,
            query_pe=queries,
            key_pe=key_pe,
        )

        # [B, Nc, 256, H, W]
        per_class = keys.reshape(
            batch_size,
            num_classes,
            height,
            width,
            embed_dim,
        ).permute(0, 1, 4, 2, 3)

        # -------------------------------------------------------------
        # Eq. (2): Conv([F^1; ...; F^Nc]) with tied weights, applied
        # to the class mean so the scale is independent of Nc.
        # -------------------------------------------------------------

        refined = self.fuse(
            per_class.mean(dim=1)
        )

        if return_per_class:
            return refined, per_class

        return refined
