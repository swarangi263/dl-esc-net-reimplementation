"""
Pseudo Prompt Generator (PPG) for ESC-Net.

Paper:
    Section 3.3 - Pseudo Prompt Generator
    Figure 3 (a) -> (e)

Given the vision-language correlation map

    C_v&l : [B, Nc, H, W]

PPG produces, for every class n, up to N_o pseudo point prompts and
N_o pseudo mask prompts that tell SAM roughly where class n is:

    (a) C^n_v&l                 raw cosine correlation
    (b) softmax                 class-specific object probability
    (c) prob > alpha            binary candidate-object mask
    (d) k-means on (y, x)       split the binary mask into N_o regions
    (e) (b) * (d)               probability restricted to each region

    point_k = highest-probability pixel of region k
    mask_k  = region k (probability-valued)

Everything is batched over B * Nc so all classes are processed in
parallel, as stated in the Figure 3 caption.

Implementation choices not fixed by the paper (see 01_README_PPG.md):

    - softmax over the CLASS dimension with temperature 0.01
      (CLIP's own logit scale is 100)
    - alpha = 0.5, so at most one class can claim a given pixel
    - k-means initialised with farthest-point sampling, run for a
      fixed number of Lloyd iterations on the GPU
    - empty / missing regions are marked with point label -1, which
      SAM's prompt encoder treats as "not a point"
    - no gradients flow through PPG (threshold / argmax / k-means are
      not differentiable); the prompts act as hints only
"""

from typing import Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


SOFTMAX_DIMS = ("class", "spatial")

INVALID_POINT_LABEL = -1
FOREGROUND_POINT_LABEL = 1


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def _pixel_grid(
    height: int,
    width: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Return the (y, x) coordinate of every cell of an H x W grid.

    Returns
    -------
    coords : Tensor
        Shape:
            [H*W, 2]
    """

    ys, xs = torch.meshgrid(
        torch.arange(height, device=device),
        torch.arange(width, device=device),
        indexing="ij",
    )

    coords = torch.stack(
        [ys, xs],
        dim=-1,
    )

    return coords.reshape(-1, 2).float()


def _farthest_point_init(
    coords: torch.Tensor,
    foreground: torch.Tensor,
    scores: torch.Tensor,
    num_clusters: int,
) -> torch.Tensor:
    """
    Pick initial k-means centers by farthest-point sampling.

    The first center is the highest-scoring foreground pixel. Every
    following center is the foreground pixel farthest from all centers
    chosen so far. This spreads the centers over separate objects,
    which is exactly what PPG needs (one region per object instance).

    If a problem has fewer foreground pixels than clusters, some
    centers are duplicates; those clusters end up empty and are later
    marked invalid. If it has no foreground at all, every cluster is
    empty.

    Parameters
    ----------
    coords : Tensor
        [P, 2] pixel coordinates.

    foreground : Tensor
        [M, P] bool, pixels that take part in clustering.

    scores : Tensor
        [M, P] probability used to choose the first center.

    Returns
    -------
    center_indices : Tensor
        [M, K] long, pixel index of each initial center.
    """

    num_problems, num_pixels = foreground.shape

    first = scores.masked_fill(
        ~foreground,
        -1.0,
    ).argmax(dim=1)

    indices = [first]

    min_dist = torch.full(
        (num_problems, num_pixels),
        float("inf"),
        device=coords.device,
    )

    for _ in range(1, num_clusters):

        last_center = coords[indices[-1]]

        dist = (
            coords.unsqueeze(0)
            - last_center.unsqueeze(1)
        ).pow(2).sum(dim=-1)

        min_dist = torch.minimum(
            min_dist,
            dist,
        )

        candidate = min_dist.masked_fill(
            ~foreground,
            -1.0,
        )

        indices.append(
            candidate.argmax(dim=1)
        )

    return torch.stack(
        indices,
        dim=1,
    )


def batched_kmeans(
    coords: torch.Tensor,
    foreground: torch.Tensor,
    scores: torch.Tensor,
    num_clusters: int,
    num_iters: int = 10,
) -> torch.Tensor:
    """
    Batched k-means on pixel locations (Figure 3 (d)).

    Solves M independent clustering problems at once. Only foreground
    pixels contribute to the cluster centers.

    Parameters
    ----------
    coords : Tensor
        [P, 2] pixel coordinates shared by all problems.

    foreground : Tensor
        [M, P] bool.

    scores : Tensor
        [M, P] probabilities, used only for initialisation.

    num_clusters : int
        K, the number of regions per problem (paper: N_o = 5).

    num_iters : int
        Number of Lloyd iterations.

    Returns
    -------
    assignment : Tensor
        [M, P] long. Cluster id in 0 ... K-1 for foreground pixels,
        -1 for background pixels.
    """

    center_indices = _farthest_point_init(
        coords,
        foreground,
        scores,
        num_clusters,
    )

    # [M, K, 2]
    centers = coords[center_indices]

    weight = foreground.float().unsqueeze(-1)

    assignment = None

    # num_iters Lloyd updates, followed by one final assignment.
    for step in range(num_iters + 1):

        # -------------------------------------------------------------
        # Squared distance of every pixel to every center.
        #
        # Computed explicitly (not torch.cdist) so that duplicate
        # centers produce bit-identical distances; argmin then always
        # assigns ties to the first duplicate, leaving the others
        # empty.
        #
        # [M, P, K]
        # -------------------------------------------------------------

        dist = (
            coords.unsqueeze(0).unsqueeze(2)
            - centers.unsqueeze(1)
        ).pow(2).sum(dim=-1)

        assignment = dist.argmin(dim=-1)

        if step == num_iters:
            break

        one_hot = F.one_hot(
            assignment,
            num_clusters,
        ).float() * weight

        # [M, K]
        counts = one_hot.sum(dim=1)

        # [M, K, 2]
        new_centers = (
            one_hot.transpose(1, 2) @ coords
        ) / counts.clamp(min=1.0).unsqueeze(-1)

        # Keep the previous center for empty clusters instead of
        # collapsing them to (0, 0).
        centers = torch.where(
            counts.unsqueeze(-1) > 0,
            new_centers,
            centers,
        )

    return assignment.masked_fill(
        ~foreground,
        -1,
    )


# ---------------------------------------------------------------------
# Pseudo Prompt Generator
# ---------------------------------------------------------------------

class PseudoPromptGenerator(nn.Module):
    """
    ESC-Net Pseudo Prompt Generator.

    Parameters
    ----------
    num_objects : int
        N_o, number of pseudo points / masks per class. Paper: 5.

    alpha : float
        Threshold applied to the probability map (Figure 3 (c)).

    temperature : float
        Correlation values are divided by this before the softmax.
        CLIP cosine similarities differ by only a few hundredths
        between classes, so without a temperature the softmax is
        nearly uniform.

    softmax_dim : str
        "class":
            softmax over the Nc classes at every pixel.
            Gives "probability that this pixel is class n";
            alpha is then an absolute probability.

        "spatial":
            softmax over the H*W pixels of each class map, divided
            by its maximum (peak = 1). alpha is then relative to the
            peak: 0.5 keeps pixels within temperature * ln 2 of the
            class's highest correlation.

    kmeans_iters : int
        Lloyd iterations for the region clustering.

    image_size : int or (int, int)
        Size of the network input image. Pseudo points are returned
        in this pixel coordinate frame, which is what SAM's prompt
        encoder expects.
    """

    def __init__(
        self,
        num_objects: int = 5,
        alpha: float = 0.5,
        temperature: float = 0.01,
        softmax_dim: str = "class",
        kmeans_iters: int = 10,
        image_size: Union[int, Sequence[int]] = 336,
    ):
        super().__init__()

        if num_objects < 1:
            raise ValueError(
                "num_objects must be >= 1."
            )

        if temperature <= 0:
            raise ValueError(
                "temperature must be > 0."
            )

        if softmax_dim not in SOFTMAX_DIMS:
            raise ValueError(
                f"softmax_dim must be one of {SOFTMAX_DIMS}, "
                f"got {softmax_dim!r}."
            )

        self.num_objects = num_objects
        self.alpha = alpha
        self.temperature = temperature
        self.softmax_dim = softmax_dim
        self.kmeans_iters = kmeans_iters
        self.image_size = self._as_hw(image_size)

    @staticmethod
    def _as_hw(
        size: Union[int, Sequence[int]],
    ) -> Tuple[int, int]:

        if isinstance(size, int):
            return (size, size)

        return (int(size[0]), int(size[1]))

    # -----------------------------------------------------------------
    # Figure 3 (b)
    # -----------------------------------------------------------------

    def probability(
        self,
        correlation: torch.Tensor,
    ) -> torch.Tensor:
        """
        [B, Nc, H, W] correlation -> [B, Nc, H, W] probability.
        """

        logits = correlation / self.temperature

        if self.softmax_dim == "class":
            return logits.softmax(dim=1)

        batch_size, num_classes, height, width = logits.shape

        probability = logits.flatten(2).softmax(dim=-1).view(
            batch_size,
            num_classes,
            height,
            width,
        )

        # Peak = 1, so the mask prompt is positive (object) inside the
        # region; raw values (sum 1 over H*W) all map to SAM background.
        return probability / probability.amax(dim=(-2, -1), keepdim=True)

    # -----------------------------------------------------------------
    # Forward
    # -----------------------------------------------------------------

    @torch.no_grad()
    def forward(
        self,
        correlation: torch.Tensor,
        image_size: Optional[Union[int, Sequence[int]]] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Parameters
        ----------
        correlation : Tensor
            C_v&l, shape [B, Nc, H, W].

        image_size : int or (int, int), optional
            Overrides the image size given at construction.

        Returns
        -------
        dict
            points        [B, Nc, K, 2]     (x, y) in input-image pixels
            point_labels  [B, Nc, K]        1 = valid, -1 = no point
            masks         [B, Nc, K, H, W]  region probability, Fig. 3 (e)
            valid         [B, Nc, K]        bool, region is non-empty

            Intermediate maps, for visualization / debugging:

            probability   [B, Nc, H, W]     Fig. 3 (b)
            foreground    [B, Nc, H, W]     Fig. 3 (c), bool
            cluster_ids   [B, Nc, H, W]     Fig. 3 (d), -1 = background
        """

        if correlation.ndim != 4:
            raise ValueError(
                "correlation must have shape [B,Nc,H,W], "
                f"but got {tuple(correlation.shape)}"
            )

        batch_size, num_classes, height, width = correlation.shape

        num_objects = self.num_objects

        image_h, image_w = (
            self.image_size
            if image_size is None
            else self._as_hw(image_size)
        )

        correlation = correlation.detach().float()

        # -------------------------------------------------------------
        # (b) probability, (c) binary candidate mask
        # -------------------------------------------------------------

        probability = self.probability(
            correlation
        )

        foreground = probability > self.alpha

        # -------------------------------------------------------------
        # (d) k-means on pixel locations, one problem per (b, n)
        # -------------------------------------------------------------

        flat_prob = probability.reshape(
            batch_size * num_classes,
            height * width,
        )

        flat_fg = foreground.reshape(
            batch_size * num_classes,
            height * width,
        )

        coords = _pixel_grid(
            height,
            width,
            correlation.device,
        )

        cluster_ids = batched_kmeans(
            coords,
            flat_fg,
            flat_prob,
            num_clusters=num_objects,
            num_iters=self.kmeans_iters,
        )

        # -------------------------------------------------------------
        # (e) probability restricted to each region
        #
        # [M, P] -> [M, K, P]
        # -------------------------------------------------------------

        region = F.one_hot(
            cluster_ids.clamp(min=0),
            num_objects,
        ).bool() & flat_fg.unsqueeze(-1)

        region = region.permute(0, 2, 1)

        region_prob = (
            region.float()
            * flat_prob.unsqueeze(1)
        )

        # -------------------------------------------------------------
        # Pseudo points: highest-probability cell of each region
        # -------------------------------------------------------------

        valid = region.any(dim=-1)

        peak = region_prob.argmax(dim=-1)

        cell_y = torch.div(
            peak,
            width,
            rounding_mode="floor",
        ).float()

        cell_x = (peak % width).float()

        # Center of the feature cell, expressed as an input-image pixel
        # index. SAM's prompt encoder adds +0.5 itself to move to the
        # pixel center, hence the -0.5 here.
        stride_y = image_h / height
        stride_x = image_w / width

        point_x = (cell_x + 0.5) * stride_x - 0.5
        point_y = (cell_y + 0.5) * stride_y - 0.5

        points = torch.stack(
            [point_x, point_y],
            dim=-1,
        ) * valid.unsqueeze(-1)

        point_labels = torch.full_like(
            peak,
            INVALID_POINT_LABEL,
        ).masked_fill(
            valid,
            FOREGROUND_POINT_LABEL,
        )

        # -------------------------------------------------------------
        # Restore [B, Nc, ...] layout
        # -------------------------------------------------------------

        return {
            "points": points.view(
                batch_size, num_classes, num_objects, 2,
            ),
            "point_labels": point_labels.view(
                batch_size, num_classes, num_objects,
            ),
            "masks": region_prob.view(
                batch_size, num_classes, num_objects, height, width,
            ),
            "valid": valid.view(
                batch_size, num_classes, num_objects,
            ),
            "probability": probability,
            "foreground": foreground,
            "cluster_ids": cluster_ids.view(
                batch_size, num_classes, height, width,
            ),
        }
