"""
ESC-Net data transforms.

Paper-specified:
    - Input image size: 336 x 336

Implementation choice:
    - OpenAI CLIP mean/std normalization
    - Optional training augmentation (augment=True) [not in paper,
      CAT-Seg mask_former_semantic mapper]: shortest edge to
      crop_size, random crop_size x crop_size crop, SSD color
      augmentation, random horizontal flip. The image is then
      resized to image_size; the mask stays at crop_size (the loss
      upsamples the logits to the mask size).

Important:
    Image and semantic mask must undergo the SAME spatial resize.
    Masks must use nearest-neighbor interpolation so that class IDs
    are not corrupted.
"""

import random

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


def color_aug_ssd(image: torch.Tensor) -> torch.Tensor:
    """
    SSD photometric distortion on a [3, H, W] image in [0, 1], as in
    CAT-Seg (ColorAugSSDTransform): brightness delta 32/255, contrast
    and saturation in [0.5, 1.5], hue delta 18 of OpenCV's 180, each
    applied with probability 0.5; contrast before or after the rest.
    """

    def maybe(fn):
        return fn() if random.random() < 0.5 else None

    def contrast():
        nonlocal image
        image = (image * random.uniform(0.5, 1.5)).clamp(0, 1)

    def brightness():
        nonlocal image
        image = (image + random.uniform(-32, 32) / 255).clamp(0, 1)

    def saturation():
        nonlocal image
        image = TF.adjust_saturation(image, random.uniform(0.5, 1.5))

    def hue():
        nonlocal image
        image = TF.adjust_hue(image, random.uniform(-0.1, 0.1))

    contrast_first = random.random() < 0.5

    maybe(brightness)
    if contrast_first:
        maybe(contrast)
    maybe(saturation)
    maybe(hue)
    if not contrast_first:
        maybe(contrast)

    return image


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

    augment : bool
        CAT-Seg training augmentation (see module docstring). The
        mask is then [crop_size, crop_size].

    crop_size : int
        Crop size for augment (CAT-Seg: 384).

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
        augment: bool = False,
        crop_size: int = 384,
    ):
        self.image_size = image_size
        self.normalize = normalize
        self.resize_mask = resize_mask
        self.augment = augment
        self.crop_size = crop_size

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
        # CAT-Seg augmentation: shortest edge -> crop_size, random
        # crop, horizontal flip. The mask keeps the crop size.
        # ---------------------------------------------------------

        if self.augment:
            image = TF.resize(
                image, self.crop_size,
                interpolation=InterpolationMode.BICUBIC, antialias=True,
            )
            mask = TF.resize(
                mask, self.crop_size,
                interpolation=InterpolationMode.NEAREST,
            )

            top = random.randint(0, image.height - self.crop_size)
            left = random.randint(0, image.width - self.crop_size)
            image = TF.crop(image, top, left, self.crop_size, self.crop_size)
            mask = TF.crop(mask, top, left, self.crop_size, self.crop_size)

            if random.random() < 0.5:
                image = TF.hflip(image)
                mask = TF.hflip(mask)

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

        if self.resize_mask and not self.augment:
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

        if self.augment:
            image = color_aug_ssd(image)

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
    augment: bool = False,
    crop_size: int = 384,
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
        augment=augment,
        crop_size=crop_size,
    )