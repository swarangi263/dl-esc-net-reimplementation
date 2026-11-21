"""
Joint image + mask transform: resize to 336 x 336 (paper Sec. 4.3),
CLIP normalisation. Masks are resized with nearest neighbour so class
IDs stay intact.

[not in paper, CAT-Seg mask_former_semantic mapper] augment=True:
shortest edge to crop_size, random crop_size crop, SSD colour
augmentation, horizontal flip; the image is then resized to
image_size and the mask kept at crop_size (the loss upsamples the
logits to the mask).
"""

import random

import numpy as np
import torch

from PIL import Image
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)

CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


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
    (PIL image, PIL mask) -> image [3, S, S] float, mask [S, S] long.

    image_size   S; None keeps the original size (evaluation resizes on
                 the GPU).
    resize_mask  False keeps the mask at its original size, where mIoU
                 is measured (evaluation).
    augment      CAT-Seg training augmentation; the mask is then
                 [crop_size, crop_size].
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

    def __call__(self, image: Image.Image, mask: Image.Image):
        if not isinstance(image, Image.Image):
            raise TypeError(
                f"image must be PIL.Image.Image, got {type(image)}"
            )

        if not isinstance(mask, Image.Image):
            raise TypeError(f"mask must be PIL.Image.Image, got {type(mask)}")

        # CAT-Seg augmentation: shortest edge -> crop_size, random
        # crop, horizontal flip. The mask keeps the crop size.

        if self.augment:
            image = TF.resize(
                image,
                self.crop_size,
                interpolation=InterpolationMode.BICUBIC,
                antialias=True,
            )
            mask = TF.resize(
                mask, self.crop_size, interpolation=InterpolationMode.NEAREST
            )

            top = random.randint(0, image.height - self.crop_size)
            left = random.randint(0, image.width - self.crop_size)
            image = TF.crop(image, top, left, self.crop_size, self.crop_size)
            mask = TF.crop(mask, top, left, self.crop_size, self.crop_size)

            if random.random() < 0.5:
                image = TF.hflip(image)
                mask = TF.hflip(mask)

        if self.image_size is not None:
            image = TF.resize(
                image,
                size=[self.image_size, self.image_size],
                interpolation=InterpolationMode.BICUBIC,
                antialias=True,
            )

        # Nearest only: interpolating labels would invent class IDs.
        if self.resize_mask and not self.augment:
            mask = TF.resize(
                mask,
                size=[self.image_size, self.image_size],
                interpolation=InterpolationMode.NEAREST,
            )

        image = TF.to_tensor(image)

        if self.augment:
            image = color_aug_ssd(image)

        if self.normalize:
            image = TF.normalize(image, mean=CLIP_MEAN, std=CLIP_STD)

        mask = np.asarray(mask)

        if mask.ndim != 2:
            raise ValueError(
                "Expected a single-channel semantic mask, "
                f"but got shape {mask.shape}"
            )

        mask = torch.from_numpy(mask.copy()).long()

        return image, mask


def build_transform(
    image_size: int = 336,
    normalize: bool = True,
    resize_mask: bool = True,
    augment: bool = False,
    crop_size: int = 384,
):
    return ESCNetTransform(
        image_size=image_size,
        normalize=normalize,
        resize_mask=resize_mask,
        augment=augment,
        crop_size=crop_size,
    )
