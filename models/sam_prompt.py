"""
SAM prompt encoder (paper Sec. 3.3, last paragraph): PPG points and
masks -> sparse prompts P_sparse and dense prompts P_dense.

SAM's PromptEncoder is rebuilt for the CLIP feature grid (21x21 for
ViT-B/16, 24x24 for ViT-L/14 at 336) instead of SAM's 64x64; none of
its pretrained weights depend on the grid, so they load with
strict=True.

SAM conventions: points (x, y) in input-image pixels; labels 1 =
foreground, -1 = "not a point"; masks are logits at 4x the grid.

    P_sparse  [B, Nc, K+1, 256]  K points + the padding token SAM adds
                                 when there is no box
    P_dense   [B, Nc, 256, H, W]
    dense_pe  [1, 256, H, W]     positional encoding of the grid
"""

from typing import Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

SAM_PROMPT_EMBED_DIM = 256
SAM_MASK_IN_CHANS = 16

SAM_CHECKPOINT_PREFIX = "prompt_encoder."


def _as_hw(size: Union[int, Sequence[int]]) -> Tuple[int, int]:

    if isinstance(size, int):
        return (size, size)

    return (int(size[0]), int(size[1]))


SAMCheckpoint = Union[str, Dict[str, torch.Tensor]]


def load_sam_checkpoint(checkpoint: SAMCheckpoint) -> Dict[str, torch.Tensor]:
    """
    State dict of a SAM checkpoint, from a path or an already-loaded
    dict, so the ~375 MB file is read only once.
    """

    if isinstance(checkpoint, dict):
        return checkpoint

    return torch.load(checkpoint, map_location="cpu", weights_only=True)


def load_sam_submodule_weights(
    module: nn.Module, checkpoint: SAMCheckpoint, prefix: str
) -> int:
    """
    Load the checkpoint tensors under ``prefix`` into ``module``
    (strict); returns how many were loaded.
    """

    state_dict = load_sam_checkpoint(checkpoint)

    sub_state = {
        key[len(prefix) :]: value
        for key, value in state_dict.items()
        if key.startswith(prefix)
    }

    if len(sub_state) == 0:
        raise RuntimeError(
            f"No '{prefix}*' keys found in the SAM checkpoint. "
            "Is this an official SAM checkpoint?"
        )

    module.load_state_dict(sub_state, strict=True)

    return len(sub_state)


def load_sam_prompt_encoder_weights(
    prompt_encoder: nn.Module, checkpoint: SAMCheckpoint
) -> int:
    """The "prompt_encoder." part of a SAM checkpoint; returns the count."""

    return load_sam_submodule_weights(
        prompt_encoder, checkpoint, SAM_CHECKPOINT_PREFIX
    )


class SAMPromptEncoderBridge(nn.Module):
    """
    feature_size    CLIP feature grid (H, W).
    image_size      input size; the frame of the PPG points.
    checkpoint      SAM checkpoint (path or state dict); None = random
                    init.
    mask_logit_eps  probabilities are clamped to [eps, 1 - eps] before
                    the logit (background ~ -9.2 for 1e-4).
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

        # Imported here so `import models` works without segment_anything.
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
                self.prompt_encoder, checkpoint
            )

    @property
    def mask_input_size(self) -> Tuple[int, int]:
        return tuple(self.prompt_encoder.mask_input_size)

    def masks_to_logits(self, masks: torch.Tensor) -> torch.Tensor:
        """
        [B, Nc, K, H, W] region probabilities -> [B*Nc, 1, 4H, 4W]
        logits. SAM takes one mask per prompt set, so the K disjoint
        regions are summed (the class probability on its foreground).
        """

        batch_size, num_classes, _, height, width = masks.shape

        merged = masks.sum(dim=2).clamp(0.0, 1.0)

        merged = merged.reshape(batch_size * num_classes, 1, height, width)

        merged = F.interpolate(
            merged,
            size=self.mask_input_size,
            mode="bilinear",
            align_corners=False,
        )

        return torch.logit(merged, eps=self.mask_logit_eps)

    def forward(
        self,
        points: torch.Tensor,
        point_labels: torch.Tensor,
        masks: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        PPG outputs: points [B, Nc, K, 2], point_labels [B, Nc, K],
        masks [B, Nc, K, H, W].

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
            batch_size * num_classes, num_objects, 2
        ).float()

        flat_labels = point_labels.reshape(
            batch_size * num_classes, num_objects
        ).int()

        mask_logits = self.masks_to_logits(masks.float())

        sparse, dense = self.prompt_encoder(
            points=(flat_points, flat_labels), boxes=None, masks=mask_logits
        )

        # Classes with no region get SAM's learned "no mask" embedding
        # instead of an all-background mask.
        has_prompt = (flat_labels == 1).any(dim=1)

        no_mask = self.prompt_encoder.no_mask_embed.weight.reshape(
            1, -1, 1, 1
        ).expand_as(dense)

        dense = torch.where(has_prompt.view(-1, 1, 1, 1), dense, no_mask)

        embed_dim = sparse.shape[-1]

        return {
            "sparse": sparse.view(batch_size, num_classes, -1, embed_dim),
            "dense": dense.view(
                batch_size, num_classes, embed_dim, height, width
            ),
            "dense_pe": self.prompt_encoder.get_dense_pe(),
            "has_prompt": has_prompt.view(batch_size, num_classes),
        }
