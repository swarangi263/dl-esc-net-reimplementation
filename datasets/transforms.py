"""
ESC-Net data transforms.

Paper-specified:
    - Input image size: 336 x 336

Implementation choice:
    - OpenAI CLIP mean/std normalization
    - No extra data augmentation yet, because the ESC-Net paper
      does not explicitly specify its augmentation policy.

Important:
    Image and semantic mask must undergo the SAME spatial resize.
    Masks must use nearest-neighbor interpolation so that class IDs
    are not corrupted.
"""

import numpy as np
import torch

from PIL import Image
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode


# Standard normalization used by OpenAI CLIP.
CLIP_MEAN = (
    0.48145466,
    0.4578275,
    0.40821073,
)

CLIP_STD = (
    0.26862954,
    0.26130258,
    0.27577711,
)


class ESCNetTransform:
    """
    Joint image + semantic-mask transform for ESC-Net.

    Parameters
    ----------
    image_size : int or None
        Target spatial resolution.

        ESC-Net uses 336 x 336 according to the paper. None keeps
        the original image size (evaluation resizes on the GPU).

    normalize : bool
        Whether to apply OpenAI CLIP normalization.

    resize_mask : bool
        True for training. False keeps the mask at its original
        resolution, which is where mIoU is measured (evaluation).

    Returns
    -------
    image : torch.FloatTensor
        Shape:
            [3, image_size, image_size]

    mask : torch.LongTensor
        Shape:
            [image_size, image_size]

        Values remain semantic class IDs.
    """

    def __init__(
        self,
        image_size: int = 336,
        normalize: bool = True,
        resize_mask: bool = True,
    ):
        self.image_size = image_size
        self.normalize = normalize
        self.resize_mask = resize_mask

    def __call__(
        self,
        image: Image.Image,
        mask: Image.Image,
    ):
        # ---------------------------------------------------------
        # Basic validation
        # ---------------------------------------------------------

        if not isinstance(image, Image.Image):
            raise TypeError(
                f"image must be PIL.Image.Image, "
                f"got {type(image)}"
            )

        if not isinstance(mask, Image.Image):
            raise TypeError(
                f"mask must be PIL.Image.Image, "
                f"got {type(mask)}"
            )

        # ---------------------------------------------------------
        # Resize RGB image
        #
        # Paper:
        #   input image -> 336 x 336
        #
        # Bicubic interpolation is appropriate for RGB imagery.
        # ---------------------------------------------------------

        if self.image_size is not None:
            image = TF.resize(
                image,
                size=[
                    self.image_size,
                    self.image_size,
                ],
                interpolation=InterpolationMode.BICUBIC,
                antialias=True,
            )

        # ---------------------------------------------------------
        # Resize semantic segmentation mask
        #
        # NEVER use bilinear/bicubic interpolation for label maps.
        # It would create artificial class IDs.
        # ---------------------------------------------------------

        if self.resize_mask:
            mask = TF.resize(
                mask,
                size=[
                    self.image_size,
                    self.image_size,
                ],
                interpolation=InterpolationMode.NEAREST,
            )

        # ---------------------------------------------------------
        # Convert image:
        #
        # PIL RGB
        #   ->
        # float tensor [3,H,W]
        #
        # Values become [0,1].
        # ---------------------------------------------------------

        image = TF.to_tensor(image)

        # ---------------------------------------------------------
        # OpenAI CLIP normalization
        # ---------------------------------------------------------

        if self.normalize:
            image = TF.normalize(
                image,
                mean=CLIP_MEAN,
                std=CLIP_STD,
            )

        # ---------------------------------------------------------
        # Convert semantic mask:
        #
        # PIL
        #   ->
        # numpy [H,W]
        #   ->
        # LongTensor [H,W]
        #
        # long/int64 is required for segmentation labels.
        # ---------------------------------------------------------

        mask = np.asarray(mask)

        # Some mask files may unexpectedly have an extra channel.
        # Semantic masks should be 2-D.
        if mask.ndim != 2:
            raise ValueError(
                "Expected a single-channel semantic mask, "
                f"but got shape {mask.shape}"
            )

        mask = torch.from_numpy(
            mask.copy()
        ).long()

        return image, mask


def build_transform(
    image_size: int = 336,
    normalize: bool = True,
    resize_mask: bool = True,
):
    """
    Helper for constructing the ESC-Net transform.

    Example
    -------
    transform = build_transform()

    image, mask = transform(image, mask)
    """

    return ESCNetTransform(
        image_size=image_size,
        normalize=normalize,
        resize_mask=resize_mask,
    )