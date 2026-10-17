"""
SAM prompt encoder bridge for ESC-Net.

Paper:
    Section 3.3 (last paragraph) - pseudo points and pseudo masks are
    embedded by SAM's prompt encoder into sparse prompt features
    P^n_sparse and dense prompt features P^n_dense.

SAM's prompt encoder was built for a 1024 x 1024 image and a 64 x 64
image embedding. ESC-Net feeds it CLIP features instead, so we build
the same PromptEncoder for the CLIP feature grid:

    ViT-B/16 @ 336:  image 336 x 336, feature grid 21 x 21
    ViT-L/14 @ 336:  image 336 x 336, feature grid 24 x 24

and then load SAM's pretrained prompt-encoder weights. None of those
weights depend on the grid size:

    pe_layer.positional_encoding_gaussian_matrix   [2, 128]
    point_embeddings.{0..3}.weight                 [1, 256]
    not_a_point_embed.weight                       [1, 256]
    mask_downscaling.*                             conv / LayerNorm2d
    no_mask_embed.weight                           [1, 256]

so they load with strict=True.

Prompt conventions (from segment_anything):

    points  : (x, y) pixel coordinates in input-image space
    labels  : 1 foreground, 0 background, -1 "not a point" (padding)
    masks   : low-resolution mask LOGITS at 4x the feature grid
              (SAM was trained with its own previous-prediction logits)

Outputs:

    P_sparse : [B, Nc, K+1, 256]
               K point tokens + 1 padding token that SAM appends when
               no box prompt is given.

    P_dense  : [B, Nc, 256, H, W]

    dense_pe : [1, 256, H, W] positional encoding of the image grid,
               needed later by the SAM transformer block.
"""

from typing import Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


SAM_PROMPT_EMBED_DIM = 256
SAM_MASK_IN_CHANS = 16

SAM_CHECKPOINT_PREFIX = "prompt_encoder."


def _as_hw(
    size: Union[int, Sequence[int]],
) -> Tuple[int, int]:

    if isinstance(size, int):
        return (size, size)

    return (int(size[0]), int(size[1]))


SAMCheckpoint = Union[str, Dict[str, torch.Tensor]]


def load_sam_checkpoint(
    checkpoint: SAMCheckpoint,
) -> Dict[str, torch.Tensor]:
    """
    Return the state dict of an official SAM checkpoint.

    Accepts a path (loaded to CPU) or an already-loaded state dict, so
    the ~375 MB file is read only once when several modules (prompt
    encoder, SAM transformer blocks) take weights from it.
    """

    if isinstance(checkpoint, dict):
        return checkpoint

    return torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=True,
    )


def load_sam_submodule_weights(
    module: nn.Module,
    checkpoint: SAMCheckpoint,
    prefix: str,
) -> int:
    """
    Load every checkpoint tensor whose key starts with ``prefix`` into
    ``module`` (prefix stripped), with strict=True.

    Returns
    -------
    num_tensors : int
        Number of tensors loaded.
    """

    state_dict = load_sam_checkpoint(checkpoint)

    sub_state = {
        key[len(prefix):]: value
        for key, value in state_dict.items()
        if key.startswith(prefix)
    }

    if len(sub_state) == 0:
        raise RuntimeError(
            f"No '{prefix}*' keys found in the SAM checkpoint. "
            "Is this an official SAM checkpoint?"
        )

    module.load_state_dict(
        sub_state,
        strict=True,
    )

    return len(sub_state)


def load_sam_prompt_encoder_weights(
    prompt_encoder: nn.Module,
    checkpoint: SAMCheckpoint,
) -> int:
    """
    Load the prompt-encoder part of an official SAM checkpoint
    (e.g. sam_vit_b_01ec64.pth) into ``prompt_encoder``.

    Only keys starting with "prompt_encoder." are used; the SAM image
    encoder and mask decoder weights are ignored here.

    Returns
    -------
    num_tensors : int
        Number of tensors loaded.
    """

    return load_sam_submodule_weights(
        prompt_encoder,
        checkpoint,
        SAM_CHECKPOINT_PREFIX,
    )


class SAMPromptEncoderBridge(nn.Module):
    """
    Embed PPG pseudo prompts with SAM's (pretrained) prompt encoder.

    Parameters
    ----------
    feature_size : int or (int, int)
        CLIP feature grid (H, W), e.g. 21 for ViT-B/16 @ 336.

    image_size : int or (int, int)
        Network input size; PPG points are expressed in this frame.

    checkpoint : str or state dict, optional
        Official SAM checkpoint (path or loaded state dict). If None,
        the prompt encoder keeps its random initialization (useful only
        for shape tests).

    mask_logit_eps : float
        Probabilities are clamped to [eps, 1-eps] before the logit
        transform. Background becomes logit(eps), about -9.2 for 1e-4.
    """

    def __init__(
        self,
        feature_size: Union[int, Sequence[int]],
        image_size: Union[int, Sequence[int]] = 336,
        checkpoint: Optional[SAMCheckpoint] = None,
        embed_dim: int = SAM_PROMPT_EMBED_DIM,
        mask_in_chans: int = SAM_MASK_IN_CHANS,
        mask_logit_eps: float = 1e-4,
    ):
        super().__init__()

        # Imported here so that `import models` does not require
        # segment_anything for the CLIP-only parts of the code base.
        from segment_anything.modeling import PromptEncoder

        self.feature_size = _as_hw(feature_size)
        self.image_size = _as_hw(image_size)
        self.mask_logit_eps = mask_logit_eps

        self.prompt_encoder = PromptEncoder(
            embed_dim=embed_dim,
            image_embedding_size=self.feature_size,
            input_image_size=self.image_size,
            mask_in_chans=mask_in_chans,
        )

        self.num_loaded_tensors = 0

        if checkpoint is not None:
            self.num_loaded_tensors = load_sam_prompt_encoder_weights(
                self.prompt_encoder,
                checkpoint,
            )

    @property
    def mask_input_size(self) -> Tuple[int, int]:
        return tuple(self.prompt_encoder.mask_input_size)

    # -----------------------------------------------------------------
    # Mask prompt
    # -----------------------------------------------------------------

    def masks_to_logits(
        self,
        masks: torch.Tensor,
    ) -> torch.Tensor:
        """
        Merge the K region masks of each class and convert them to the
        mask-logit format SAM expects.

        SAM accepts ONE dense mask per prompt set, so the K regions are
        summed. PPG regions are disjoint, so the sum is the class
        probability map restricted to the foreground (Figure 3 (e)).

        Parameters
        ----------
        masks : Tensor
            [B, Nc, K, H, W] region probabilities from PPG.

        Returns
        -------
        mask_logits : Tensor
            [B*Nc, 1, 4H, 4W]
        """

        batch_size, num_classes, _, height, width = masks.shape

        merged = masks.sum(dim=2).clamp(0.0, 1.0)

        merged = merged.reshape(
            batch_size * num_classes,
            1,
            height,
            width,
        )

        merged = F.interpolate(
            merged,
            size=self.mask_input_size,
            mode="bilinear",
            align_corners=False,
        )

        return torch.logit(
            merged,
            eps=self.mask_logit_eps,
        )

    # -----------------------------------------------------------------
    # Forward
    # -----------------------------------------------------------------

    def forward(
        self,
        points: torch.Tensor,
        point_labels: torch.Tensor,
        masks: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Parameters
        ----------
        points : Tensor
            [B, Nc, K, 2] PPG points, (x, y) in input-image pixels.

        point_labels : Tensor
            [B, Nc, K] with 1 = valid, -1 = no point.

        masks : Tensor
            [B, Nc, K, H, W] PPG region probabilities.

        Returns
        -------
        dict
            sparse      [B, Nc, K+1, C]
            dense       [B, Nc, C, H, W]
            dense_pe    [1, C, H, W]
            has_prompt  [B, Nc] bool, class has >= 1 valid point
        """

        batch_size, num_classes, num_objects, _ = points.shape

        height, width = masks.shape[-2:]

        if (height, width) != self.feature_size:
            raise ValueError(
                f"Mask grid {(height, width)} does not match the "
                f"bridge feature_size {self.feature_size}."
            )

        flat_points = points.reshape(
            batch_size * num_classes,
            num_objects,
            2,
        ).float()

        flat_labels = point_labels.reshape(
            batch_size * num_classes,
            num_objects,
        ).int()

        mask_logits = self.masks_to_logits(
            masks.float()
        )

        sparse, dense = self.prompt_encoder(
            points=(flat_points, flat_labels),
            boxes=None,
            masks=mask_logits,
        )

        # -------------------------------------------------------------
        # Classes with no candidate region at all get SAM's learned
        # "no mask" embedding instead of an all-background mask.
        # -------------------------------------------------------------

        has_prompt = (
            flat_labels == 1
        ).any(dim=1)

        no_mask = self.prompt_encoder.no_mask_embed.weight.reshape(
            1, -1, 1, 1,
        ).expand_as(dense)

        dense = torch.where(
            has_prompt.view(-1, 1, 1, 1),
            dense,
            no_mask,
        )

        embed_dim = sparse.shape[-1]

        return {
            "sparse": sparse.view(
                batch_size, num_classes, -1, embed_dim,
            ),
            "dense": dense.view(
                batch_size, num_classes, embed_dim, height, width,
            ),
            "dense_pe": self.prompt_encoder.get_dense_pe(),
            "has_prompt": has_prompt.view(
                batch_size, num_classes,
            ),
        }
