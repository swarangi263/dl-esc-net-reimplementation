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

Implementation choices not fixed by the paper (see 02_README_SAM.md):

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

    - Memory: the two-way block runs on B * Nc copies of the feature
      map, which does not fit for large Nc (171 train, 847 / 459
      test). Classes are processed in chunks of class_chunk_size and
      the class mean is a running sum over chunks divided by Nc (not
      a mean of chunk means, which would over-weight a smaller last
      chunk). With checkpoint_chunks, each chunk is recomputed in the
      backward pass instead of keeping its activations (training
      only). Neither option changes the result.

    - [ablation, sam_block.per_class_vlf] forward_per_class also
      returns Conv(F^n_v) for every class, so the VLF of class n can
      read its own prompted features. Because the 1x1 conv is affine,
      their class mean equals F'_v above exactly.
"""

from typing import Optional

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as checkpoint_activations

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

    class_chunk_size : int, optional
        Number of classes per two-way attention call. None processes
        all classes in one call.

    checkpoint_chunks : bool
        Recompute each class chunk in the backward pass instead of
        storing its activations. Only active in training mode.
    """

    def __init__(
        self,
        vision_dim: int,
        sam_layer_index: int = 0,
        checkpoint: Optional[SAMCheckpoint] = None,
        class_chunk_size: Optional[int] = 16,
        checkpoint_chunks: bool = False,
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

        if class_chunk_size is not None and class_chunk_size < 1:
            raise ValueError(
                f"class_chunk_size must be >= 1 or None, "
                f"got {class_chunk_size}"
            )

        self.vision_dim = vision_dim
        self.embed_dim = embed_dim
        self.sam_layer_index = sam_layer_index
        self.class_chunk_size = class_chunk_size
        self.checkpoint_chunks = checkpoint_chunks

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

    # -----------------------------------------------------------------
    # Input checks
    # -----------------------------------------------------------------

    def _validate(
        self,
        vision_features: torch.Tensor,
        sparse_prompts: torch.Tensor,
        dense_prompts: torch.Tensor,
        dense_pe: torch.Tensor,
    ):
        """
        Fail early, with a readable message, if the PPG / prompt
        encoder outputs do not match F_v.
        """

        if vision_features.ndim != 4:
            raise ValueError(
                f"F_v must be [B, C, H, W], "
                f"got {tuple(vision_features.shape)}."
            )

        batch_size, channels, height, width = vision_features.shape

        if channels != self.vision_dim:
            raise ValueError(
                f"Expected F_v with {self.vision_dim} channels, "
                f"got {channels}."
            )

        if (
            sparse_prompts.ndim != 4
            or sparse_prompts.shape[0] != batch_size
            or sparse_prompts.shape[-1] != self.embed_dim
            or min(sparse_prompts.shape[1:3]) < 1
        ):
            raise ValueError(
                f"Sparse prompts must be [{batch_size}, Nc, T, "
                f"{self.embed_dim}] with Nc, T >= 1, "
                f"got {tuple(sparse_prompts.shape)}."
            )

        num_classes = sparse_prompts.shape[1]

        expected_dense = (
            batch_size, num_classes, self.embed_dim, height, width,
        )

        if tuple(dense_prompts.shape) != expected_dense:
            raise ValueError(
                f"Dense prompts must be {expected_dense} (F_v grid), "
                f"got {tuple(dense_prompts.shape)}."
            )

        expected_pe = (1, self.embed_dim, height, width)

        if tuple(dense_pe.shape) != expected_pe:
            raise ValueError(
                f"dense_pe must be {expected_pe}, "
                f"got {tuple(dense_pe.shape)}."
            )

        for name, tensor in (
            ("F_v", vision_features),
            ("sparse prompts", sparse_prompts),
            ("dense prompts", dense_prompts),
            ("dense_pe", dense_pe),
        ):

            if not tensor.is_floating_point():
                raise ValueError(f"{name} must be floating point.")

            if tensor.device != vision_features.device:
                raise ValueError(
                    f"{name} is on {tensor.device}, "
                    f"F_v is on {vision_features.device}."
                )

    # -----------------------------------------------------------------
    # One chunk of classes
    # -----------------------------------------------------------------

    def _refine_chunk(
        self,
        image: torch.Tensor,
        sparse_prompts: torch.Tensor,
        dense_prompts: torch.Tensor,
        dense_pe: torch.Tensor,
    ) -> torch.Tensor:
        """
        (F^n_v)' = BCA(SA(P^n), F_v) for the classes of one chunk.

        image          [B, 256, H, W]   projected F_v
        sparse_prompts [B, n, T, 256]
        dense_prompts  [B, n, 256, H, W]
        dense_pe       [1, 256, H, W]

        returns        [B, n, 256, H, W]
        """

        batch_size, num_classes, num_tokens, embed_dim = (
            sparse_prompts.shape
        )

        height, width = image.shape[-2:]

        # Prompts follow F_v's dtype (fp16 / bf16 under autocast).
        dtype = image.dtype

        # -------------------------------------------------------------
        # SAM: image embedding + dense prompt, one copy per class
        #
        # [B, 256, H, W] -> [B, n, 256, H, W]
        # -------------------------------------------------------------

        image = image.unsqueeze(1) + dense_prompts.to(dtype)

        # [B*n, H*W, 256]
        keys = image.flatten(3).transpose(2, 3).reshape(
            batch_size * num_classes,
            height * width,
            embed_dim,
        )

        # [1, H*W, 256], broadcast over B*n
        key_pe = dense_pe.to(dtype).flatten(2).transpose(1, 2)

        # [B*n, T, 256]
        queries = sparse_prompts.to(dtype).reshape(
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

        # [B, n, 256, H, W]
        return keys.reshape(
            batch_size,
            num_classes,
            height,
            width,
            embed_dim,
        ).permute(0, 1, 4, 2, 3)

    def _refine_chunk_sum(self, *args) -> torch.Tensor:
        """
        Class sum of one chunk, [B, 256, H, W]. Checkpointed as a whole
        so the per-class maps of the chunk are not stored.
        """

        return self._refine_chunk(*args).sum(dim=1)

    def _refine_chunk_fused(self, *args) -> torch.Tensor:
        """
        Conv(F^n_v) for the classes of one chunk, [B, n, C, H, W].
        """

        maps = self._refine_chunk(*args)

        batch_size, num_classes = maps.shape[:2]

        fused = self.fuse(maps.flatten(0, 1))

        return fused.view(
            batch_size, num_classes, *fused.shape[1:],
        )

    def forward_per_class(
        self,
        vision_features: torch.Tensor,
        sparse_prompts: torch.Tensor,
        dense_prompts: torch.Tensor,
        dense_pe: torch.Tensor,
    ):
        """
        [ablation, sam_block.per_class_vlf] Same inputs as forward.

        Returns
        -------
        refined : Tensor
            F'_v, [B, C, H, W], equal to forward()'s output.

        per_class : Tensor
            Conv(F^n_v) for every class, [B, Nc, C, H, W]. With
            checkpoint_chunks, only these outputs are stored per chunk.
        """

        self._validate(
            vision_features,
            sparse_prompts,
            dense_prompts,
            dense_pe,
        )

        num_classes = sparse_prompts.shape[1]

        chunk_size = self.class_chunk_size or num_classes

        use_checkpoint = (
            self.checkpoint_chunks
            and self.training
            and torch.is_grad_enabled()
        )

        image = self.proj_in(vision_features)

        chunks = []

        for start in range(0, num_classes, chunk_size):

            chunk = slice(start, start + chunk_size)

            args = (
                image,
                sparse_prompts[:, chunk],
                dense_prompts[:, chunk],
                dense_pe,
            )

            if use_checkpoint:
                chunks.append(
                    checkpoint_activations(
                        self._refine_chunk_fused,
                        *args,
                        use_reentrant=False,
                    )
                )
            else:
                chunks.append(self._refine_chunk_fused(*args))

        per_class = torch.cat(chunks, dim=1)

        return per_class.mean(dim=1), per_class

    # -----------------------------------------------------------------
    # Forward
    # -----------------------------------------------------------------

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
            [B, Nc, 256, H, W]. Holds every class at once, so use it
            for inspection, not in training.
        """

        self._validate(
            vision_features,
            sparse_prompts,
            dense_prompts,
            dense_pe,
        )

        num_classes = sparse_prompts.shape[1]

        chunk_size = self.class_chunk_size or num_classes

        use_checkpoint = (
            self.checkpoint_chunks
            and self.training
            and torch.is_grad_enabled()
            and not return_per_class
        )

        # [B, C, H, W] -> [B, 256, H, W], once for all classes
        image = self.proj_in(vision_features)

        # -------------------------------------------------------------
        # Running class sum over chunks
        # -------------------------------------------------------------

        class_sum = None
        per_class_chunks = []

        for start in range(0, num_classes, chunk_size):

            chunk = slice(start, start + chunk_size)

            args = (
                image,
                sparse_prompts[:, chunk],
                dense_prompts[:, chunk],
                dense_pe,
            )

            if return_per_class:
                maps = self._refine_chunk(*args)
                per_class_chunks.append(maps)
                chunk_sum = maps.sum(dim=1)

            elif use_checkpoint:
                chunk_sum = checkpoint_activations(
                    self._refine_chunk_sum,
                    *args,
                    use_reentrant=False,
                )

            else:
                chunk_sum = self._refine_chunk_sum(*args)

            class_sum = (
                chunk_sum
                if class_sum is None
                else class_sum + chunk_sum
            )

        # -------------------------------------------------------------
        # Eq. (2): Conv([F^1; ...; F^Nc]) with tied weights, applied
        # to the class mean so the scale is independent of Nc.
        # -------------------------------------------------------------

        refined = self.fuse(
            class_sum / num_classes
        )

        if return_per_class:
            return refined, torch.cat(per_class_chunks, dim=1)

        return refined
