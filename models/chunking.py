"""
Class chunking for modules that process every class independently
(VLF, mask decoder).

These modules run on B * Nc copies of the feature map, which does not
fit in memory for large Nc (171 train, 847 / 459 test). Splitting the
classes into chunks and concatenating the outputs gives exactly the
same result, because no class reads another class's input. With
checkpointing, each chunk is recomputed in the backward pass instead
of keeping its activations.
"""

from typing import Callable, Optional, Sequence, Union

import torch
from torch.utils.checkpoint import checkpoint as checkpoint_activations


def run_class_chunks(
    fn: Callable[..., torch.Tensor],
    per_class: Union[torch.Tensor, Sequence[torch.Tensor]],
    *shared,
    chunk_size: Optional[int],
    use_checkpoint: bool,
) -> torch.Tensor:
    """
    fn(per_class[:, chunk], *shared) for every chunk of classes,
    concatenated along dim 1.

    per_class      [B, Nc, ...], split along the class dimension; a
                   tuple of such tensors is split together and passed
                   as the first arguments
    shared         passed unchanged to every chunk (e.g. F'_v, the
                   full F_l, CLIP skips)
    chunk_size     classes per call; None = all classes in one call
    use_checkpoint recompute chunks in the backward pass; only applied
                   when gradients are enabled
    """

    per_class = (
        (per_class,) if torch.is_tensor(per_class) else tuple(per_class)
    )

    num_classes = per_class[0].shape[1]

    chunk_size = chunk_size or num_classes

    use_checkpoint = use_checkpoint and torch.is_grad_enabled()

    outputs = []

    for start in range(0, num_classes, chunk_size):

        args = (
            *(t[:, start : start + chunk_size] for t in per_class),
            *shared,
        )

        if use_checkpoint:
            outputs.append(
                checkpoint_activations(fn, *args, use_reentrant=False)
            )
        else:
            outputs.append(fn(*args))

    return torch.cat(outputs, dim=1)
